"""Generate the fresh instances of the pre-registered study (PROTOCOL.md, section 4).

Writes ``puzzles/generated/prereg.jsonl`` (same format as ``test.jsonl``,
plus a ``set`` field: P, E1, E2 or E3). Seeds use the prefix 2, disjoint
from ``test.jsonl`` (0) and ``tuning.jsonl`` (1); the script also asserts
that no generated puzzle equals an existing one. Deterministic.

    uv run python bench/prereg/make_instances.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sudoku_ga.grid import is_solution  # noqa: E402
from sudoku_ga.instances import generate  # noqa: E402

GEN = ROOT / "puzzles" / "generated"
PREFIX = 2

# (set, n, given fractions, puzzles per p)
SPEC = [
    ("P", 25, [0.30, 0.35, 0.40, 0.45, 0.50], 40),
    ("E1", 36, [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60], 4),
    ("E2", 49, [0.40, 0.45, 0.50], 2),
    ("E3", 16, [0.30, 0.35, 0.40], 8),
    ("E3", 25, [0.55, 0.60], 8),
]


def seed_of(n: int, p: float, idx: int) -> int:
    return PREFIX * 10**7 + n * 10**5 + round(p * 100) * 100 + idx


def main() -> None:
    existing = set()
    old_seeds = set()
    for name in ("test", "tuning"):
        for line in (GEN / f"{name}.jsonl").open():
            r = json.loads(line)
            existing.add(tuple(r["cells"]))
            old_seeds.add(r["seed"])
    rows = []
    for tag, n, ps, count in SPEC:
        for p in ps:
            for idx in range(count):
                seed = seed_of(n, p, idx)
                assert seed not in old_seeds
                puzzle, full = generate(n, p, seed)
                assert is_solution(full)
                cells = puzzle.ravel().tolist()
                assert tuple(cells) not in existing, "duplicate of an existing puzzle"
                existing.add(tuple(cells))
                rows.append(
                    {
                        "id": f"pre-{tag}-n{n}-p{p:.2f}-{idx}",
                        "set": tag,
                        "n": n,
                        "p": p,
                        "seed": seed,
                        "givens": int((puzzle > 0).sum()),
                        "cells": cells,
                    }
                )
                print(rows[-1]["id"], flush=True)
    with (GEN / "prereg.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
