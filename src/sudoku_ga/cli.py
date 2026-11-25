"""Command-line interface: ``sudoku-ga solve PUZZLE [options]``."""

from __future__ import annotations

import argparse
import json
import sys

from .ga import GAConfig, MemeticSudokuGA
from .grid import format_grid, is_solution, load_puzzles


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="sudoku-ga", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("solve", help="solve one puzzle")
    s.add_argument("puzzle", help="puzzle file (instance or one-per-line format) or 81-char string")
    s.add_argument("--index", type=int, default=0, help="which puzzle of a multi-puzzle file")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--pop", type=int, default=GAConfig.pop_size, help="population size")
    s.add_argument("--gens", type=int, default=GAConfig.max_generations, help="generation cap")
    s.add_argument("--time-limit", type=float, default=None, help="seconds")
    s.add_argument("--no-propagation", action="store_true", help="ablation: givens only")
    s.add_argument("--no-local-search", action="store_true", help="ablation: plain GA")
    s.add_argument("--gui", action="store_true", help="Tkinter grid + live fitness plot")
    s.add_argument("--json", action="store_true", help="print stats as JSON")
    w = sub.add_parser("web", help="browser demo on http://127.0.0.1:8000 (live solver)")
    w.add_argument("--host", default="127.0.0.1", help="interface to bind (default: localhost)")
    w.add_argument("--port", type=int, default=8000, help="0 = pick a free port")
    w.add_argument("--open", action="store_true", help="open the page in the default browser")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.cmd == "web":
        from .web import serve

        try:
            serve(args.host, args.port, open_browser=args.open)
        except OSError as exc:
            print(f"error: cannot listen on {args.host}:{args.port} ({exc}); try --port 0")
            return 2
        return 0
    puzzles = load_puzzles(args.puzzle)
    puzzle = puzzles[args.index]
    cfg = GAConfig(
        pop_size=args.pop,
        elites=min(GAConfig.elites, max(1, args.pop // 5)),
        max_generations=args.gens,
        time_limit=args.time_limit,
        propagation=not args.no_propagation,
        local_search=not args.no_local_search,
    )
    ga = MemeticSudokuGA(puzzle, cfg, seed=args.seed)

    if args.gui:
        from .gui import run_gui

        result = run_gui(ga)
    else:
        result = ga.run()

    stats = {
        "solved": result.solved,
        "valid": bool(is_solution(result.grid, puzzle)),
        "best_fitness": result.best_fitness,
        "generations": result.generations,
        "fitness_evals": result.fitness_evals,
        "ls_neighbour_evals": result.ls_neighbour_evals,
        "restarts": result.restarts,
        "seconds": round(result.seconds, 4),
        "givens": int((puzzle > 0).sum()),
        "forced_by_propagation": result.forced_cells,
        "solved_by_propagation": result.solved_by_propagation,
        "seed": args.seed,
    }
    if args.json:
        print(json.dumps({**stats, "grid": result.grid.tolist()}))
    else:
        print("Puzzle:")
        print(format_grid(puzzle))
        print("\nSolution:" if result.solved else "\nBest grid found (not solved):")
        print(format_grid(result.grid))
        print()
        for k, v in stats.items():
            print(f"{k:>24}: {v}")
    return 0 if result.solved else 1


if __name__ == "__main__":
    sys.exit(main())
