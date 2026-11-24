# sudoku-ga: a memetic genetic algorithm for Sudoku

A numpy-vectorised **memetic (hybrid) genetic algorithm** for Sudoku (9x9, 16x16,
25x25): constraint propagation shrinks the search space, a permutation encoding
makes one constraint family impossible to violate, and a cheap local search polishes
the elites. It ships with an exact solver used as a correctness oracle, a
benchmark against this repository's original GA, ablations, and a Tkinter viewer
with a live Fitness-vs-Generation plot.

> **Scope, honestly.** A GA is not a good way to solve Sudoku. The 60-line exact
> solver in `oracle.py` solves every benchmark puzzle in milliseconds; the GA
> solves easy puzzles and fails on the hard ones. This project is a study of how far
> problem-specific design (propagation, encoding, local search) moves a
> metaheuristic on a constraint-satisfaction problem, measured rigorously.

## History

The first version of this repo (Feb 2024, now in [`legacy/`](legacy/)) was a Tkinter
front-end around a GA **adapted from
[ctjacobs/sudoku-genetic-algorithm](https://github.com/ctjacobs/sudoku-genetic-algorithm)**
(Copyright (c) 2009, 2017 Christian Thomas Jacobs). In Nov 2026 I rewrote the
solver from scratch as the `sudoku_ga` package below. The legacy script is kept,
clearly attributed and excluded from this repo's licence, only as the benchmark
baseline.

## Method

```
puzzle ──► propagation ──► init population ──► ┌─ evaluate (column+box conflicts)
           (naked +         (rows = permutations  │  elites ──► swap hill climb
            hidden singles)  honouring domains)    │  tournament ► row crossover ► domain-legal swaps
                                                   └─ stagnation ► stronger mutation ► restart
```

| Component | Design | Why |
|---|---|---|
| Propagation (`propagate.py`) | Candidate domains as an `(n, n, n)` bool array; naked singles + hidden singles (rows, columns, boxes) to a fixpoint; contradiction detection | Sound (never removes a solution value, tested against the oracle); fixes forced cells and shrinks every open cell's domain before any evolution. Alone it finishes 40/50 of Norvig's easy50 |
| Chromosome (`ga.py`) | Full grid; each row a permutation of 1..n agreeing with fixed cells | Row constraints hold by construction, so the GA only searches over column/box conflicts |
| Fitness | `sum over columns and boxes of (n - #distinct digits)`; 0 = solved | Integer, exact, vectorised over the population with one-hot counts |
| Selection | Tournament (k = 3), elitism (10 of 150) | Simple, scale-free |
| Crossover | Row-wise uniform: each child row copied whole from one parent | Preserves row validity and fixed cells |
| Mutation | Poisson(λ) swaps of two open cells in a row, only if both digits stay inside their cells' domains | Never re-introduces a value propagation ruled out |
| Local search | Batched best-improvement swap hill climb on the elites: the conflict delta of every legal swap is computed from column/box digit counts in O(#pairs), the best strictly improving swap is applied, up to 30 steps | Turns the GA into a memetic algorithm; cheap because it is fully vectorised across individuals and moves |
| Adaptation | λ = 1 + (generations since last improvement)/50, capped at 6 | More exploration when stuck |
| Restarts | Re-seed the population after 50 generations without improvement | Escapes the "fitness 2" local optima that dominate hard puzzles |
| Reproducibility | One `numpy.random.Generator` per run, seeded | Same seed → identical run (tested) |

The oracle (`oracle.py`) is a small bitmask depth-first search with
minimum-remaining-values branching. It is used in tests (solution validity,
uniqueness, propagation soundness) and as the speed reference in the benchmark.

Hyper-parameters (population 150, 10 elites, restart after 50 stalled
generations, no plateau moves) were chosen from a 5-config pilot on 6 easy50
puzzles and top95[0:5], one seed, 4 s each; top95[0:10] is excluded from the
benchmark.

## Benchmark

BENCH_PLACEHOLDER

## Install and use

Requires [uv](https://docs.astral.sh/uv/) (or any Python ≥ 3.10 with numpy).

```bash
git clone https://github.com/VamsidharKolukuluri/Sudoku && cd Sudoku
uv sync                                     # numpy + dev tools
uv run sudoku-ga solve instances/instance-1.txt --seed 1
uv run sudoku-ga solve puzzles/easy50.txt --index 7 --pop 150 --gens 5000
uv run sudoku-ga solve "4.....8.5.3..........7......2.....6.....8.4......1.......6.3.7.5..2.....1.4......" --time-limit 10 --json
uv run sudoku-ga solve instances/instance-1.txt --gui   # Tkinter grid + live fitness plot
uv run sudoku-ga solve puzzles/top95.txt --index 12 --no-propagation --no-local-search   # ablations
```

`PUZZLE` is a file in the repo's `instances/` format (header lines then rows,
`-1` = blank), a file with one 81-character puzzle per line (`0` or `.` = blank),
or an 81-character string. Headless mode prints the solution and run statistics
(generations, fitness evaluations, local-search move evaluations, restarts,
cells forced by propagation) and exits non-zero if unsolved.

The `--gui` window keeps the original project's feature (a grid that updates
during the run beside a live Fitness-vs-Generation plot) and additionally shades
givens grey, propagation-forced cells blue and conflicting digits red.

### Tests and lint

```bash
uv run pytest        # 23 tests: propagation soundness, GA invariants, fitness, oracle agreement
uv run ruff check . && uv run ruff format --check .
```

### Reproduce the benchmark

```bash
uv run python bench/run_bench.py            # appends to bench/results/runs.csv, skips finished runs
uv run python bench/report.py               # writes summary.md and time_to_solve.png
```

## Layout

```
src/sudoku_ga/   grid.py (I/O, validity)  propagate.py  ga.py  oracle.py  cli.py  gui.py
tests/           pytest suite
bench/           run_bench.py, report.py, results/ (raw CSV, summary, plot)
legacy/          original 2024 script (ctjacobs-derived GA) + headless wrapper
instances/       the original 15 puzzles (9x9, 16x16, 25x25)
puzzles/         Norvig's easy50 / top95 / hardest (MIT, see puzzles/README.md)
```

## Licence

MIT for everything except `legacy/sudoku_legacy.py` (see [`legacy/README.md`](legacy/README.md))
and the third-party puzzle files (see [`puzzles/README.md`](puzzles/README.md)).
