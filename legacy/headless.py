"""Run the legacy GA (``legacy/sudoku_legacy.py``) without opening a window.

The legacy script drives a Tkinter/matplotlib viewer from inside its main
loop. Here the viewer class is replaced by a stub whose ``root.update()`` is
called once per generation; the stub counts generations and enforces a
wall-clock limit. Fitness evaluations are counted by wrapping
``Candidate.update_fitness``. The GA code itself is not modified.

Only 9x9 puzzles are supported (the legacy code hard-codes ``Nd = 9``).
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_PATH = Path(__file__).with_name("sudoku_legacy.py")


class _Timeout(Exception):
    pass


class _Label:
    def config(self, **_):
        pass


@dataclass
class LegacyResult:
    solved: bool
    grid: np.ndarray | None
    generations: int
    fitness_evals: int
    restarts: int
    seconds: float


def _load_module():
    import matplotlib

    from legacy.build_legacy import ensure_built

    ensure_built()  # the 2024 file is rebuilt from upstream, not stored in the repo

    matplotlib.use("Agg")  # the legacy module imports the TkAgg canvas class
    spec = importlib.util.spec_from_file_location("sudoku_legacy", _PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_MOD = None


def solve_legacy(puzzle: np.ndarray, seed: int, time_limit: float) -> LegacyResult:
    global _MOD
    if _MOD is None:
        _MOD = _load_module()
    mod = _MOD
    if puzzle.shape != (9, 9):
        raise ValueError("legacy GA only supports 9x9 puzzles")

    state = {"gens": 0, "restarts": 0, "evals": 0}
    t0 = time.perf_counter()

    class _Root:
        def update(self):
            if time.perf_counter() - t0 > time_limit:
                raise _Timeout

    class _Viewer:
        def __init__(self):
            self.root = _Root()
            self.generation_label = _Label()
            self.fitness_label = _Label()
            self.solution_label = _Label()
            self.time_label = _Label()

            class _Seeding(_Label):
                def config(self, text="", **_):
                    if text.startswith("Re-seeded"):
                        state["restarts"] += 1

            self.seeding_label = _Seeding()

        def update_matplotlib_figure(self, generations, fitness_values):
            state["gens"] = len(generations)

        def display_matrix(self, matrix):
            pass

        def run(self):
            pass

    original_fitness = mod.Candidate.update_fitness

    def counted_fitness(self):
        state["evals"] += 1
        return original_fitness(self)

    mod.GeneticAlgorithmViewer = _Viewer
    mod.Candidate.update_fitness = counted_fitness
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - the legacy code uses the global numpy RNG
    s = mod.Sudoku()
    s.given = mod.Given([[int(v) for v in row] for row in puzzle])
    grid = None
    try:
        with contextlib.redirect_stdout(io.StringIO()):  # legacy prints progress
            cand = s.solve()
        if cand is not None:
            grid = np.array(cand.values, dtype=np.int8)
    except _Timeout:
        pass
    finally:
        mod.Candidate.update_fitness = original_fitness
    return LegacyResult(
        solved=grid is not None,
        grid=grid,
        generations=state["gens"],
        fitness_evals=state["evals"],
        restarts=state["restarts"],
        seconds=time.perf_counter() - t0,
    )
