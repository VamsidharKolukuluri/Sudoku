"""Generate the Lewis-style instances for the large-puzzle benchmark.

Writes ``puzzles/generated/test.jsonl`` (benchmark) and
``puzzles/generated/tuning.jsonl`` (hyper-parameter tuning only; disjoint
seeds). One JSON object per line: id, n, p, seed, cells (row-major, 0 =
blank). Deterministic: re-running reproduces the files byte for byte.

    uv run python bench/large/make_instances.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sudoku_ga.grid import is_solution  # noqa: E402
from sudoku_ga.instances import generate  # noqa: E402

OUT = ROOT / "puzzles" / "generated"
P_SWEEP = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]

# (n, given fractions, instances per (n, p))
TEST = [
    (9, [0.30, 0.40, 0.50], 4),
    (16, P_SWEEP, 4),
    (25, P_SWEEP, 4),
    (36, P_SWEEP, 4),
    (49, [0.40, 0.45, 0.50], 2),
]
TUNING = [(25, [0.40, 0.45], 3), (36, [0.40, 0.45], 3)]


def seed_of(n: int, p: float, idx: int, tuning: bool) -> int:
    return (1 if tuning else 0) * 10**7 + n * 10**5 + round(p * 100) * 100 + idx


def build(spec, tuning: bool) -> list[dict]:
    rows = []
    for n, ps, count in spec:
        for p in ps:
            for idx in range(count):
                seed = seed_of(n, p, idx, tuning)
                puzzle, full = generate(n, p, seed)
                assert is_solution(full)
                tag = "tune" if tuning else "test"
                rows.append(
                    {
                        "id": f"{tag}-n{n}-p{p:.2f}-{idx}",
                        "n": n,
                        "p": p,
                        "seed": seed,
                        "givens": int((puzzle > 0).sum()),
                        "cells": puzzle.ravel().tolist(),
                    }
                )
                print(rows[-1]["id"], flush=True)
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, spec, tuning in [("tuning", TUNING, True), ("test", TEST, False)]:
        rows = build(spec, tuning)
        with (OUT / f"{name}.jsonl").open("w") as f:
            for r in rows:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
