"""Runner of the pre-registered study (PROTOCOL.md, section 5).

Phases run in order, each with its own job list shuffled by
``random.Random(20261125)``: ``P`` (primary, 25x25 p 0.30-0.50, 30 s),
``E3`` (16x16 low p, 25x25 high p, 30 s), ``E`` (E1 36x36 + E2 49x49,
300 s). Python solvers and SAT go through ``bench/large/run_large.py``'s
``run_one``; ``cpp-*`` solvers through ``sudoku_ga.compiled``. One run per
worker process at a time (4 workers). Every claimed solution is re-checked
with ``grid.is_solution``. Resumable: finished (solver, instance, seed)
rows in the CSV are skipped. Machine and load information goes to
``bench/results/prereg_machine.log`` (at start and every 60 s).

    SUDOKU_ACS_BIN=/path/to/acs_hybrid \\
        uv run --group bench python bench/prereg/run_prereg.py --phases P E3 E
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import os
import platform
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "bench" / "large"))

SOLVERS = [
    "aco",
    "h-prop-guided-restarts:u200",
    "h-prop-interleaved:u200",
    "sat",
    "cpp-acs",
    "cpp-guided-restarts:u200",
    "cpp-interleaved:u200",
]
CPP_MODES = {"cpp-acs": "acs", "cpp-guided-restarts": "guided", "cpp-interleaved": "interleaved"}
DETERMINISTIC = {"sat"}
PHASES = {"P": ["P"], "E3": ["E3"], "E": ["E1", "E2"]}
SEEDS = {"P": 5, "E3": 5, "E1": 3, "E2": 3}
CAPS = {"P": 30.0, "E3": 30.0, "E1": 300.0, "E2": 300.0}
SHUFFLE_SEED = 20261125

FIELDS = [
    "phase",
    "set",
    "solver",
    "instance",
    "n",
    "p",
    "seed",
    "time_limit_s",
    "solved",
    "valid",
    "seconds",
    "iterations",
    "nodes",
    "restarts",
    "best_cost",
    "finisher",
    "givens",
    "cycles",
    "aco_time",
    "dfs_time",
    "killed",
    "invalid_claim",
    "worker_pid",
    "finished_at",
]


def load(path: Path = ROOT / "puzzles" / "generated" / "prereg.jsonl") -> list[dict]:
    with Path(path).open() as f:
        return [json.loads(line) for line in f]


def run_cpp_spec(spec: str, cells: list[int], n: int, seed: int, limit: float) -> dict:
    from run_large import parse_solver

    from sudoku_ga.compiled import run_cpp

    name, kw = parse_solver(spec)
    puzzle = np.array(cells, dtype=np.int8).reshape(n, n)
    d = run_cpp(puzzle, CPP_MODES[name], limit, seed=seed, luby_unit=kw.get("luby_unit", 200))
    return dict(
        grid=d["grid"],
        seconds=d["seconds"],
        nodes=d.get("nodes", ""),
        restarts=d.get("restarts", ""),
        cycles=d.get("cycles", ""),
        iterations=d.get("cycles", ""),
        finisher=d.get("finisher", ""),
        aco_time=d.get("aco_time", ""),
        dfs_time=d.get("dfs_time", ""),
        killed=int(d.get("killed", False)),
        invalid_claim=d.get("invalid_claim", ""),
    )


def worker(job: tuple) -> dict:
    from run_large import run_one

    from sudoku_ga.grid import is_solution

    phase, spec, inst, seed, limit = job
    n = inst["n"]
    if spec.startswith("cpp-"):
        res = run_cpp_spec(spec, inst["cells"], n, seed, limit)
    else:
        res = run_one(spec, inst["cells"], n, seed, limit)
    grid = res.pop("grid")
    puzzle = np.array(inst["cells"], dtype=np.int8).reshape(n, n)
    valid = grid is not None and bool(is_solution(np.asarray(grid), puzzle))
    if valid and float(res["seconds"]) > limit:  # finished, but after the cap
        valid = False
    row = {k: "" for k in FIELDS}
    row.update(
        phase=phase,
        set=inst["set"],
        solver=spec,
        instance=inst["id"],
        n=n,
        p=inst["p"],
        seed=seed,
        time_limit_s=limit,
        solved=int(valid),
        valid=int(valid),
        givens=inst["givens"],
        worker_pid=os.getpid(),
        finished_at=round(time.time(), 1),
        **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in res.items()},
    )
    return row


def _cmd(args: list[str]) -> str:
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"<{e}>"


def machine_info(workers: int) -> dict:
    import numpy

    try:
        import pysat

        pysat_v = pysat.__version__
    except ImportError:
        pysat_v = "absent"
    binp = os.environ.get("SUDOKU_ACS_BIN", "")
    bin_hash = hashlib.sha256(Path(binp).read_bytes()).hexdigest() if binp else ""
    return {
        "platform": platform.platform(),
        "cpu": _cmd(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "ncpu": os.cpu_count(),
        "perflevels": _cmd(
            ["sysctl", "-n", "hw.perflevel0.physicalcpu", "hw.perflevel1.physicalcpu"]
        ).split(),
        "memsize": _cmd(["sysctl", "-n", "hw.memsize"]),
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "pysat": pysat_v,
        "cxx": _cmd(["c++", "--version"]).splitlines()[0] if _cmd(["c++", "--version"]) else "",
        "git_head": _cmd(["git", "-C", str(ROOT), "rev-parse", "HEAD"]),
        "git_dirty": bool(_cmd(["git", "-C", str(ROOT), "status", "--porcelain", "-uno"])),
        "acs_bin": binp,
        "acs_bin_sha256": bin_hash,
        "workers": workers,
    }


def log_load(path: Path, stop: threading.Event) -> None:
    while not stop.is_set():
        with path.open("a") as f:
            la = os.getloadavg()
            f.write(json.dumps({"t": round(time.time(), 1), "load": [round(x, 2) for x in la]}))
            f.write("\n")
        stop.wait(60)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phases", nargs="+", default=["P", "E3", "E"], choices=list(PHASES))
    ap.add_argument("--solvers", nargs="+", default=SOLVERS)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "bench" / "results" / "prereg_runs.csv"))
    ap.add_argument("--log", default=str(ROOT / "bench" / "results" / "prereg_machine.log"))
    ap.add_argument("--limit-instances", type=int, default=None, help="dry runs only")
    ap.add_argument("--instances", default=None, help="dry runs only (default prereg.jsonl)")
    args = ap.parse_args()

    out, log = Path(args.out), Path(args.log)
    out.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as f:
        f.write(
            json.dumps(
                {"t": round(time.time(), 1), "start": machine_info(args.workers), "argv": sys.argv}
            )
            + "\n"
        )
    stop = threading.Event()
    threading.Thread(target=log_load, args=(log, stop), daemon=True).start()

    insts = load(args.instances) if args.instances else load()
    seen = set()
    if out.exists():
        with out.open() as f:
            seen = {(r["solver"], r["instance"], r["seed"]) for r in csv.DictReader(f)}
    new_file = not out.exists()
    t_start = time.time()
    with out.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for phase in args.phases:
            sets = PHASES[phase]
            jobs = []
            for spec in args.solvers:
                for s in sets:
                    chosen = [i for i in insts if i["set"] == s][: args.limit_instances]
                    seeds = [0] if spec in DETERMINISTIC else range(SEEDS[s])
                    for inst in chosen:
                        for seed in seeds:
                            if (spec, inst["id"], str(seed)) not in seen:
                                jobs.append((phase, spec, inst, seed, CAPS[s]))
            random.Random(SHUFFLE_SEED).shuffle(jobs)
            print(
                f"# phase {phase}: {len(jobs)} runs, {args.workers} workers -> {out}",
                file=sys.stderr,
                flush=True,
            )
            with mp.get_context("spawn").Pool(args.workers) as pool:
                for k, row in enumerate(pool.imap_unordered(worker, jobs, chunksize=1), 1):
                    w.writerow(row)
                    f.flush()
                    print(
                        f"[{phase} {k}/{len(jobs)} {time.time() - t_start:7.0f}s] "
                        f"{row['solver']:28s} {row['instance']:24s} s={row['seed']} "
                        f"solved={row['solved']} t={float(row['seconds']):.3f}",
                        flush=True,
                    )
            with log.open("a") as lf:
                lf.write(json.dumps({"t": round(time.time(), 1), "phase_done": phase}) + "\n")
    stop.set()


if __name__ == "__main__":
    main()
