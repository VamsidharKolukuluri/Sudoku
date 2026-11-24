"""Benchmark runner: legacy GA vs. memetic GA (and ablations) vs. exact oracle.

Every (solver, puzzle, seed) run gets the same wall-clock cap. Results are
appended to ``bench/results/runs.csv`` one row per run, so the script can be
run in chunks (``--solvers`` / ``--sets``) and resumed: rows already present
are skipped.

Example::

    uv run python bench/run_bench.py --solvers memetic --sets repo easy --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import csv
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from legacy.headless import solve_legacy  # noqa: E402
from sudoku_ga import GAConfig, is_solution, load_puzzles, propagate, solve  # noqa: E402
from sudoku_ga.oracle import solve_exact  # noqa: E402

OUT = ROOT / "bench" / "results" / "runs.csv"
FIELDS = [
    "solver", "set", "puzzle", "size", "seed", "time_limit_s", "solved", "valid",
    "seconds", "generations", "fitness_evals", "ls_neighbour_evals", "restarts",
    "best_fitness", "open_after_singles", "oracle_nodes",
]  # fmt: skip

GA_VARIANTS = {
    "memetic": GAConfig(),
    "memetic-no-prop": GAConfig(propagation=False),
    "memetic-no-ls": GAConfig(local_search=False),
}


def puzzle_sets() -> dict[str, list[tuple[str, np.ndarray]]]:
    """Fixed, documented puzzle selection (see README "Benchmark")."""
    sets: dict[str, list[tuple[str, np.ndarray]]] = {}
    inst = sorted((ROOT / "instances").glob("instance-*.txt"), key=lambda p: int(p.stem[9:]))
    repo = [(p.stem, load_puzzles(p)[0]) for p in inst]
    sets["repo"] = [x for x in repo if x[1].shape == (9, 9)]
    sets["repo-large"] = [x for x in repo if x[1].shape != (9, 9)]
    easy = list(enumerate(load_puzzles(ROOT / "puzzles" / "easy50.txt")))
    hard_easy = [(f"easy50-{i:02d}", p) for i, p in easy if not propagate(p).solved]
    trivial = [(f"easy50-{i:02d}", p) for i, p in easy if propagate(p).solved][:10]
    sets["easy"] = hard_easy + trivial
    top = load_puzzles(ROOT / "puzzles" / "top95.txt")
    # top95[0:5] were used for the hyper-parameter pilot; benchmark on [10:20].
    sets["top95"] = [(f"top95-{i:02d}", top[i]) for i in range(10, 20)]
    return sets


def done_keys() -> set[tuple[str, str, str, str]]:
    if not OUT.exists():
        return set()
    with OUT.open() as f:
        return {(r["solver"], r["set"], r["puzzle"], r["seed"]) for r in csv.DictReader(f)}


def run_one(solver: str, puzzle: np.ndarray, seed: int, limit: float) -> dict:
    if solver == "oracle":
        t0 = time.perf_counter()
        sols, nodes = solve_exact(puzzle)
        dt = time.perf_counter() - t0
        grid = sols[0] if sols else None
        return dict(solved=grid is not None, grid=grid, seconds=dt, oracle_nodes=nodes)
    if solver == "legacy":
        r = solve_legacy(puzzle, seed=seed, time_limit=limit)
        return dict(
            solved=r.solved, grid=r.grid, seconds=r.seconds, generations=r.generations,
            fitness_evals=r.fitness_evals, restarts=r.restarts,
        )  # fmt: skip
    cfg = GA_VARIANTS[solver]
    cfg = GAConfig(**{**cfg.__dict__, "time_limit": limit, "max_generations": 10**9})
    r = solve(puzzle, seed=seed, config=cfg)
    return dict(
        solved=r.solved, grid=r.grid, seconds=r.seconds, generations=r.generations,
        fitness_evals=r.fitness_evals, ls_neighbour_evals=r.ls_neighbour_evals,
        restarts=r.restarts, best_fitness=r.best_fitness,
    )  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--solvers", nargs="+", default=["oracle", *GA_VARIANTS, "legacy"])
    ap.add_argument("--sets", nargs="+", default=["repo", "repo-large", "easy", "top95"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--time-limit", type=float, default=10.0)
    args = ap.parse_args()

    sets = puzzle_sets()
    seen = done_keys()
    new_file = not OUT.exists()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    print(f"# {platform.platform()} python {platform.python_version()}", file=sys.stderr)
    with OUT.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for solver in args.solvers:
            seeds = [0] if solver == "oracle" else args.seeds
            for set_name in args.sets:
                for pid, puzzle in sets[set_name]:
                    if solver == "legacy" and puzzle.shape != (9, 9):
                        continue  # legacy code hard-codes 9x9
                    for seed in seeds:
                        if (solver, set_name, pid, str(seed)) in seen:
                            continue
                        res = run_one(solver, puzzle, seed, args.time_limit)
                        grid = res.pop("grid")
                        valid = grid is not None and is_solution(grid, puzzle)
                        row = {k: "" for k in FIELDS}
                        row.update(
                            solver=solver, set=set_name, puzzle=pid, size=puzzle.shape[0],
                            seed=seed, time_limit_s=args.time_limit,
                            solved=int(bool(res.pop("solved")) and valid), valid=int(valid),
                            open_after_singles=int((propagate(puzzle).grid == 0).sum()),
                            **{k: (round(v, 5) if isinstance(v, float) else v)
                               for k, v in res.items()},
                        )  # fmt: skip
                        w.writerow(row)
                        f.flush()
                        print(
                            f"{solver:16s} {set_name:10s} {pid:12s} seed={seed} "
                            f"solved={row['solved']} t={row['seconds']}",
                            flush=True,
                        )


if __name__ == "__main__":
    main()
