from pathlib import Path

import pytest

from sudoku_ga import load_puzzles

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def easy():
    return load_puzzles(ROOT / "puzzles" / "easy50.txt")


@pytest.fixture(scope="session")
def top95():
    return load_puzzles(ROOT / "puzzles" / "top95.txt")


@pytest.fixture(scope="session")
def instances():
    files = sorted((ROOT / "instances").glob("instance-*.txt"), key=lambda p: int(p.stem[9:]))
    return [load_puzzles(p)[0] for p in files]
