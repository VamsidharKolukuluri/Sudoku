"""Rebuild ``legacy/sudoku_legacy.py`` (the 2024 baseline) without vendoring it.

The 2024 script's genetic algorithm is adapted from
https://github.com/ctjacobs/sudoku-genetic-algorithm, which has no licence, so
that code is not stored in this repository. Instead this script downloads the
upstream ``sudoku.py`` at a pinned commit, checks its sha256, and assembles the
2024 file from ``sudoku_legacy.recipe.json``: line ranges of the upstream file
plus the text written for this repo (the Tkinter/matplotlib viewer, the header
and the 2024 edits). The result is checked against the sha256 of the original
2024 file, so the benchmark baseline is byte-for-byte the code that was measured.

    uv run python legacy/build_legacy.py          # writes legacy/sudoku_legacy.py

``legacy/headless.py`` calls :func:`ensure_built` itself, so the benchmark runs
it on first use (it needs network access once).
"""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECIPE = HERE / "sudoku_legacy.recipe.json"
OUTPUT = HERE / "sudoku_legacy.py"
CACHE = HERE / "_upstream" / "sudoku.py"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _upstream(spec: dict) -> bytes:
    if CACHE.exists() and _sha256(CACHE.read_bytes()) == spec["sha256"]:
        return CACHE.read_bytes()
    owner_repo = spec["repo"].removeprefix("https://github.com/")
    url = f"https://raw.githubusercontent.com/{owner_repo}/{spec['commit']}/{spec['path']}"
    with urllib.request.urlopen(url, timeout=30) as r:  # noqa: S310 (fixed https URL)
        data = r.read()
    if _sha256(data) != spec["sha256"]:
        raise RuntimeError(f"upstream file at {url} does not match the pinned sha256")
    CACHE.parent.mkdir(exist_ok=True)
    CACHE.write_bytes(data)
    return data


def build() -> Path:
    recipe = json.loads(RECIPE.read_text())
    up = _upstream(recipe["upstream"]).decode().splitlines()
    out: list[str] = []
    for seg in recipe["segments"]:
        if "up" in seg:
            a, b = seg["up"]
            out += [line.rstrip() for line in up[a - 1 : b]]
        else:
            out += seg["text"].split("\n")
    data = ("\n".join(out) + "\n").encode()
    if _sha256(data) != recipe["output_sha256"]:
        raise RuntimeError("rebuilt legacy/sudoku_legacy.py does not match the recorded sha256")
    OUTPUT.write_bytes(data)
    return OUTPUT


def ensure_built() -> Path:
    if OUTPUT.exists():
        return OUTPUT
    return build()


if __name__ == "__main__":
    print(f"wrote {build()}", file=sys.stderr)
