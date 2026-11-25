"""Large-puzzle benchmark: exact DFS+MRV baseline vs randomised solvers vs hybrids.

Instances come from ``puzzles/generated/{test,tuning}.jsonl``
(``make_instances.py``). Every run gets the same wall-clock cap and runs in
its own worker process (single-threaded solver; the two portfolio hybrids
use two threads that share one core under the GIL). Jobs are shuffled with
a fixed seed before being handed to the workers, so no solver is
systematically scheduled on the slower efficiency cores. Results are
appended one row per run to the CSV (resumable: finished runs are skipped).
Every claimed solution is re-checked with ``grid.is_solution`` against the
puzzle; ``solved`` = 1 only if that check passes.

    uv run --group bench python bench/large/run_large.py --workers 4
    uv run --group bench python bench/large/run_large.py --set tuning --solvers h-restarts:u500 ...
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

FIELDS = [
    "solver", "instance", "n", "p", "seed", "time_limit_s", "solved", "valid", "seconds",
    "iterations", "nodes", "restarts", "best_cost", "finisher", "givens", "worker_pid",
]  # fmt: skip

DETERMINISTIC = {"dfs-mrv", "dlx", "dfs-prop", "sat"}


def load(name: str) -> list[dict]:
    with (ROOT / "puzzles" / "generated" / f"{name}.jsonl").open() as f:
        return [json.loads(line) for line in f]


def parse_solver(spec: str) -> tuple[str, dict]:
    """``h-restarts:u500`` -> ("h-restarts", {"luby_unit": 500}); ``h-guided:w20``."""
    name, _, opts = spec.partition(":")
    kw = {}
    for tok in filter(None, opts.split(",")):
        if tok[0] == "u":
            kw["luby_unit"] = int(tok[1:])
        elif tok[0] == "w":
            kw["warmup_cycles"] = int(tok[1:])
        else:
            raise ValueError(f"bad option {tok!r} in {spec!r}")
    return name, kw


def run_one(spec: str, cells: list[int], n: int, seed: int, limit: float) -> dict:
    from sudoku_ga.abc_bee import ABCConfig, ABCSudoku
    from sudoku_ga.aco import ACOConfig, ACOSudoku
    from sudoku_ga.ga import GAConfig, MemeticSudokuGA
    from sudoku_ga.hybrid import HybridConfig, HybridSudoku
    from sudoku_ga.oracle import solve_exact
    from sudoku_ga.reference import solve_dfs_prop, solve_dlx, solve_sat_capped, timed
    from sudoku_ga.sa import SAConfig, SASudoku

    puzzle = np.array(cells, dtype=np.int8).reshape(n, n)
    name, kw = parse_solver(spec)
    out: dict = {}
    if name == "dfs-mrv":  # the unmodified baseline (oracle.py)
        t0 = time.perf_counter()
        sols, nodes = solve_exact(puzzle, progress=lambda *_: time.perf_counter() - t0 > limit)
        out = dict(grid=sols[0] if sols else None, seconds=time.perf_counter() - t0, nodes=nodes)
    elif name == "sat":
        r = solve_sat_capped(puzzle, limit)
        out = dict(grid=r["grid"], seconds=r["seconds"], nodes=r["work"])
    elif name in ("dlx", "dfs-prop"):
        fn = {"dlx": solve_dlx, "dfs-prop": solve_dfs_prop}[name]
        r = timed(fn, puzzle, limit)
        out = dict(grid=r["grid"], seconds=r["seconds"], nodes=r["work"])
    elif name == "memetic":
        ga = MemeticSudokuGA(puzzle, GAConfig(time_limit=limit, max_generations=10**9), seed)
        r = ga.run()
        out = dict(grid=r.grid, seconds=r.seconds, iterations=r.generations,
                   restarts=r.restarts, best_cost=r.best_fitness)  # fmt: skip
    else:
        if name == "aco":
            solver = ACOSudoku(puzzle, ACOConfig(time_limit=limit), seed)
        elif name == "sa":
            solver = SASudoku(puzzle, SAConfig(time_limit=limit), seed)
        elif name == "abc":
            solver = ABCSudoku(puzzle, ABCConfig(time_limit=limit), seed)
        elif name.startswith("h-prop-"):
            from sudoku_ga.hybrid_prop import PropHybridSudoku

            cfg = HybridConfig(mode=name[2:], time_limit=limit, **kw)
            solver = PropHybridSudoku(puzzle, cfg, seed)
        elif name.startswith("h-"):
            cfg = HybridConfig(mode=name[2:], time_limit=limit, **kw)
            solver = HybridSudoku(puzzle, cfg, seed)
        else:
            raise ValueError(f"unknown solver {spec!r}")
        r = solver.run()
        out = dict(grid=r.grid, seconds=r.seconds, iterations=r.iterations, nodes=r.nodes,
                   restarts=r.restarts, best_cost=r.best_cost,
                   finisher=getattr(solver, "finisher", ""))  # fmt: skip
    return out


def worker(job: tuple) -> dict:
    from sudoku_ga.grid import is_solution

    spec, inst, seed, limit = job
    n = inst["n"]
    res = run_one(spec, inst["cells"], n, seed, limit)
    grid = res.pop("grid")
    puzzle = np.array(inst["cells"], dtype=np.int8).reshape(n, n)
    valid = grid is not None and bool(is_solution(np.asarray(grid), puzzle))
    row = {k: "" for k in FIELDS}
    row.update(
        solver=spec, instance=inst["id"], n=n, p=inst["p"], seed=seed, time_limit_s=limit,
        solved=int(valid), valid=int(valid), givens=inst["givens"], worker_pid=os.getpid(),
        **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in res.items()},
    )  # fmt: skip
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="test", choices=["test", "tuning"])
    ap.add_argument("--solvers", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--sizes", nargs="+", type=int, default=None)
    ap.add_argument("--time-limit", type=float, default=30.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out = Path(args.out or ROOT / "bench" / "results" / f"large_{args.set}.csv")
    insts = [i for i in load(args.set) if args.sizes is None or i["n"] in args.sizes]
    seen = set()
    if out.exists():
        with out.open() as f:
            seen = {(r["solver"], r["instance"], r["seed"]) for r in csv.DictReader(f)}
    jobs = []
    for spec in args.solvers:
        seeds = [0] if parse_solver(spec)[0] in DETERMINISTIC else args.seeds
        for inst in insts:
            for seed in seeds:
                if (spec, inst["id"], str(seed)) not in seen:
                    jobs.append((spec, inst, seed, args.time_limit))
    random.Random(12345).shuffle(jobs)
    print(
        f"# {platform.platform()} python {platform.python_version()}: "
        f"{len(jobs)} runs, {args.workers} workers -> {out}",
        file=sys.stderr,
        flush=True,
    )
    new_file = not out.exists()
    out.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    with out.open("a", newline="") as f, mp.get_context("spawn").Pool(args.workers) as pool:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for k, row in enumerate(pool.imap_unordered(worker, jobs, chunksize=1), 1):
            w.writerow(row)
            f.flush()
            print(
                f"[{k}/{len(jobs)} {time.time() - t_start:7.0f}s] {row['solver']:22s} "
                f"{row['instance']:20s} s={row['seed']} solved={row['solved']} "
                f"t={float(row['seconds']):.3f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
