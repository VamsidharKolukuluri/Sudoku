"""Solver registry for the CLI and the browser demo (non-GA solvers).

Each entry builds a solver with the common ``run(callback, stop)`` interface
(see ``common.py``) from a puzzle, a seed and a time limit.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .abc_bee import ABCConfig, ABCSudoku
from .aco import ACOConfig, ACOSudoku
from .hybrid import HybridConfig, HybridSudoku
from .hybrid_prop import PropHybridSudoku
from .sa import SAConfig, SASudoku

Factory = Callable[[np.ndarray, int, "float | None"], object]

# id -> (label, cost description, iteration name, factory)
META: dict[str, tuple[str, str, str, Factory]] = {
    "aco": (
        "Ant colony + propagation (Lloyd & Amos ACS)",
        "Unfixed cells",
        "Cycle",
        lambda p, s, t: ACOSudoku(p, ACOConfig(time_limit=t), s),
    ),
    "sa": (
        "Simulated annealing (Lewis)",
        "Missing digits (rows+cols)",
        "Move block",
        lambda p, s, t: SASudoku(p, SAConfig(time_limit=t), s),
    ),
    "abc": (
        "Artificial bee colony",
        "Missing digits (rows+cols)",
        "Cycle",
        lambda p, s, t: ABCSudoku(p, ABCConfig(time_limit=t), s),
    ),
    "h-restarts": (
        "Hybrid: DFS+MRV with Luby restarts (random value order)",
        "Open cells",
        "Restart",
        lambda p, s, t: HybridSudoku(p, HybridConfig(mode="restarts", time_limit=t), s),
    ),
    "h-guided-restarts": (
        "Hybrid: DFS+MRV, pheromone value order + Luby restarts",
        "Open cells",
        "Restart",
        lambda p, s, t: HybridSudoku(p, HybridConfig(mode="guided-restarts", time_limit=t), s),
    ),
    "h-prop-guided-restarts": (
        "Hybrid: DFS+MRV+singles, pheromone value order + Luby restarts",
        "Open cells",
        "Restart",
        lambda p, s, t: PropHybridSudoku(
            p, HybridConfig(mode="prop-guided-restarts", luby_unit=200, time_limit=t), s
        ),
    ),
    "h-portfolio-shared": (
        "Hybrid: ACO racing restart DFS, shared pheromone",
        "Open cells",
        "Restart",
        lambda p, s, t: HybridSudoku(p, HybridConfig(mode="portfolio-shared", time_limit=t), s),
    ),
}


def build(solver_id: str, puzzle: np.ndarray, seed: int, time_limit: float | None):
    return META[solver_id][3](puzzle, seed, time_limit)
