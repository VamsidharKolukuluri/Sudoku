"""Validation gate for the compiled solvers (PROTOCOL.md section 3).

Uses only existing instances (top95/easy50/instances, ``test.jsonl``,
``tuning.jsonl``), never ``prereg.jsonl``. Writes
``bench/results/prereg_validation.json``; the numbers go into
``bench/prereg/ADDENDUM.md``.

    SUDOKU_ACS_BIN=... uv run --group bench python bench/prereg/validate_cpp.py
"""

from __future__ import annotations

import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def _gen(name: str) -> list[dict]:
    return [json.loads(line) for line in (ROOT / "puzzles/generated" / f"{name}.jsonl").open()]


def gate1() -> dict:
    """C++ DFS (ascending, no cutoff) vs oracle on solvability; valid grids."""
    from sudoku_ga import load_puzzles
    from sudoku_ga.compiled import run_cpp
    from sudoku_ga.grid import is_solution
    from sudoku_ga.oracle import solve_exact

    puzzles = []
    for f in ("easy50.txt", "top95.txt"):
        puzzles += load_puzzles(ROOT / "puzzles" / f)
    for p in sorted((ROOT / "instances").glob("instance-*.txt")):
        puzzles += load_puzzles(p)
    gen = [
        np.array(r["cells"], dtype=np.int8).reshape(r["n"], r["n"])
        for r in _gen("test")
        if r["n"] in (9, 16)
    ]
    agree = valid = 0
    oracle_checked = 0
    failures = []
    for k, pz in enumerate(puzzles + gen):
        d = run_cpp(pz, "dfs", 60)
        ok = d["solved"] == 1 and bool(is_solution(d["grid"], pz))
        valid += ok
        if pz.shape[0] == 9:
            sols, _ = solve_exact(pz)
            oracle_checked += 1
            agree += bool(sols) == bool(d["solved"])
        else:  # generated: solvable by construction
            agree += ok
        if not ok:
            failures.append(k)
    return dict(
        puzzles=len(puzzles) + len(gen),
        nine_by_nine_vs_oracle=oracle_checked,
        agree=agree,
        valid=valid,
        failures=failures,
    )


def _job(job):
    from sudoku_ga.compiled import run_cpp
    from sudoku_ga.grid import is_solution

    mode, r, seed, cap = job
    pz = np.array(r["cells"], dtype=np.int8).reshape(r["n"], r["n"])
    d = run_cpp(pz, mode, cap, seed=seed)
    ok = d["grid"] is not None and bool(is_solution(d["grid"], pz))
    return dict(
        mode=mode,
        instance=r["id"],
        n=r["n"],
        seed=seed,
        solved=int(d["solved"]),
        valid=int(ok),
        seconds=d["seconds"],
        cycles=d.get("cycles"),
        restarts=d.get("restarts"),
        nodes=d.get("nodes"),
        finisher=d.get("finisher"),
        aco_time=d.get("aco_time"),
        dfs_time=d.get("dfs_time"),
        invalid_claim=d.get("invalid_claim"),
        killed=d.get("killed"),
    )


def main() -> None:
    out: dict = {"gate1": gate1()}
    print(json.dumps(out["gate1"]), flush=True)
    jobs = [
        (m, r, s, 30.0)
        for m in ("acs", "guided", "interleaved", "colony")
        for r in _gen("tuning")
        for s in (0, 1, 2)
    ]
    with mp.get_context("spawn").Pool(4) as pool:
        runs = list(pool.imap_unordered(_job, jobs, chunksize=1))
    out["runs"] = runs
    claimed = [r for r in runs if r["solved"]]
    out["gate2"] = dict(
        runs=len(runs),
        solved=len(claimed),
        valid=sum(r["valid"] for r in claimed),
        invalid_claims=sum(bool(r["invalid_claim"]) for r in runs),
    )
    hyb = [r for r in runs if r["mode"] in ("guided", "interleaved")]
    ratios = [r["aco_time"] / r["dfs_time"] for r in hyb if r["restarts"] and r["restarts"] >= 10]
    out["gate3"] = dict(
        hybrid_runs=len(hyb),
        with_10plus_restarts=len(ratios),
        ratio_min=min(ratios),
        ratio_max=max(ratios),
        ratio_median=float(np.median(ratios)),
        within_0_5_to_2=sum(0.5 <= x <= 2 for x in ratios),
    )
    g4 = {}
    for m in ("acs", "colony"):
        ts = [
            r["seconds"] if r["solved"] else np.inf for r in runs if r["mode"] == m and r["n"] == 25
        ]
        g4[m] = dict(
            solved=int(np.isfinite(ts).sum()),
            runs=len(ts),
            median_s=float(np.quantile(ts, 0.5, method="inverted_cdf")),
        )
    col = [r for r in runs if r["mode"] == "colony" and r["n"] == 25 and r["solved"]]
    g4["colony_cycles_median"] = float(np.median([r["cycles"] for r in col])) if col else None
    out["gate4"] = g4
    path = ROOT / "bench" / "results" / "prereg_validation.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "runs"}, indent=1))


if __name__ == "__main__":
    main()
