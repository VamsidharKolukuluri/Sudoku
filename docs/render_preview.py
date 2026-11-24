"""Render a static preview of what the ``--gui`` window shows for one seeded run.

uv run python docs/render_preview.py   # writes docs/preview.png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sudoku_ga import GAConfig, load_puzzles, propagate, solve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
puzzles = [p for p in load_puzzles(ROOT / "puzzles" / "easy50.txt") if not propagate(p).solved]
puzzle = puzzles[0]
res = solve(puzzle, seed=0, config=GAConfig())
forced = (propagate(puzzle).grid > 0) & (puzzle == 0)

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4.4), dpi=150, width_ratios=[1, 1.3])
for r in range(9):
    for c in range(9):
        bg = "#e6e6e6" if puzzle[r, c] else "#dbeafe" if forced[r, c] else "white"
        ax.add_patch(plt.Rectangle((c, 8 - r), 1, 1, fc=bg, ec="#999", lw=0.5))
        ax.text(c + 0.5, 8.5 - r, str(res.grid[r, c]), ha="center", va="center", fontsize=13)
for k in range(0, 10, 3):
    ax.plot([k, k], [0, 9], color="black", lw=2)
    ax.plot([0, 9], [k, k], color="black", lw=2)
ax.set_xlim(0, 9)
ax.set_ylim(0, 9)
ax.set_aspect("equal")
ax.axis("off")
ax.set_title(
    f"easy50 puzzle, seed 0: solved in {res.generations} generations\n"
    "grey = given, blue = propagation, white = GA",
    fontsize=9,
)
bx.plot(range(len(res.history)), res.history, color="#2a78d6", lw=2)
for i in range(1, len(res.history)):
    if res.history[i] > res.history[i - 1]:  # population re-seeded after stagnation
        bx.axvline(i, color="#999", ls="--", lw=1)
        bx.text(i + 1, max(res.history), "restart", fontsize=8, color="#555", va="top")
bx.set_xlabel("Generation")
bx.set_ylabel("Best fitness (column + box conflicts)")
bx.set_title("Fitness vs. generation", fontsize=10)
bx.grid(alpha=0.25)
for side in ("top", "right"):
    bx.spines[side].set_visible(False)
fig.tight_layout()
fig.savefig(ROOT / "docs" / "preview.png")
print(res.generations, res.restarts, res.history[:5])
