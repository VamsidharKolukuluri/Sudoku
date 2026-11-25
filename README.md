# sudoku-ga: a memetic genetic algorithm for Sudoku

A numpy-vectorised **memetic (hybrid) genetic algorithm** for Sudoku (9x9, 16x16,
25x25): constraint propagation shrinks the search space, a permutation encoding
makes one constraint family impossible to violate, and a cheap local search polishes
the elites. It ships with an exact solver used as a correctness oracle, a
benchmark against this repository's original GA, ablations, a Tkinter viewer
with a live Fitness-vs-Generation plot, and a local **browser demo** that streams
the running solver to a web page in real time (`uv run sudoku-ga web`).

> **Scope, honestly.** A GA is not a good way to solve Sudoku. The ~85-line exact
> solver in `oracle.py` solves every benchmark puzzle in at most 0.13 s; the GA
> solves easy puzzles but under a quarter of runs on hard ones (7/30 on top95). This project is a study of how far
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

All numbers below come from [`bench/results/runs.csv`](bench/results/runs.csv)
(567 runs, one row each) via `bench/report.py`; the full tables are in
[`bench/results/summary.md`](bench/results/summary.md).

**Setup.** Every run has a 10 s wall-clock cap, single thread, Apple M3 Pro,
Python 3.12, numpy 2.5. GA variants and the legacy GA run seeds 0, 1, 2; the
deterministic oracle runs once. Solve time includes propagation. A run counts as
solved only if the returned grid is a valid completion of the puzzle (checked
independently; no run reported success with an invalid grid). Total benchmark
time was about 30 min.

| Puzzle set | n puzzles | Source |
|---|---|---|
| repo 9x9 | 9 | `instances/instance-1..9` (this repo's original puzzles) |
| repo 16x16 / 25x25 | 6 | `instances/instance-10..15` (legacy GA is 9x9-only, not run) |
| easy50 sample | 20 | the 10 easy50 puzzles that naked/hidden singles do **not** finish, plus the first 10 they do |
| top95[10:20] | 10 | Norvig's hard set; top95[0:10] was used for tuning and is excluded |

Solved runs / total runs (median seconds over solved runs):

| Solver | repo 9x9 | repo 16x16/25x25 | easy50 sample | top95[10:20] |
|---|---|---|---|---|
| exact oracle (DFS + MRV) | 9/9 (0.00004 s) | 6/6 (0.0002 s) | 20/20 (0.0002 s) | **10/10 (0.006 s)** |
| memetic GA (full) | 27/27 (0.0003 s) | 18/18 (0.001 s) | 59/60 (0.0008 s) | 7/30 (6.0 s) |
| ablation: no local search | 27/27 (0.0003 s) | 18/18 (0.001 s) | 60/60 (0.009 s) | 8/30 (2.1 s) |
| ablation: no propagation | 27/27 (0.007 s) | 18/18 (0.02 s) | 55/60 (0.26 s) | 3/30 (5.5 s) |
| legacy GA (2024 baseline) | 26/27 (0.05 s) | not run | 22/60 (3.5 s) | 0/30 |

![Fraction of 9x9 runs solved vs time](bench/results/time_to_solve.png)

Pooled over all 117 9x9 runs per GA solver, the share solved within 10 s is
79% (93/117) for the memetic GA, 81% (95/117) without local search, 73% (85/117)
without propagation and 41% (48/117) for the legacy GA.

**What this shows.**

- **Against the original GA:** the rewrite solves 59/60 easy50-sample runs vs
  22/60, and 7/30 top95 runs vs 0/30, and is about 150x faster on the 9x9 repo
  instances (median 0.0003 s vs 0.048 s).
- **Propagation is the biggest single win.** All 15 repo instances and 10 of the
  20 easy50-sample puzzles are finished by naked/hidden singles alone (0
  generations). Turning propagation off drops top95 success from 7/30 to 3/30
  and makes the easy50 sample far slower (median 0.26 s vs 0.0008 s per
  solved run).
- **Local search did not pay off at this budget.** Without it the GA did as well
  or slightly better (easy50 60/60 vs 59/60; top95 8/30 vs 7/30). With n = 30
  runs on 10 hard puzzles that difference is noise, but there is no evidence the
  hill climb helps; it costs evaluations that the plain GA spends on more
  generations.
- **Hard puzzles remain hard for the GA.** On top95 the full GA solves only 5 of
  10 puzzles in at least one of 3 seeds; unsolved runs stall at fitness 2 (two
  conflicting cells), the classic deceptive local optimum for permutation
  encodings, even with restarts.
- **An exact solver is the right tool.** The small oracle solves every puzzle,
  including all of top95[10:20], in at most 0.13 s (median 0.006 s on top95). The GA is a study in
  metaheuristic design, not a competitive Sudoku solver.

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
uv run sudoku-ga web                                    # browser demo, see below
```

`PUZZLE` is a file in the repo's `instances/` format (header lines then rows,
`-1` = blank), a file with one 81-character puzzle per line (`0` or `.` = blank),
or an 81-character string. Headless mode prints the solution and run statistics
(generations, fitness evaluations, local-search move evaluations, restarts,
cells forced by propagation) and exits non-zero if unsolved.

The `--gui` window keeps the original project's feature (a grid that updates
during the run beside a live Fitness-vs-Generation plot) and additionally shades
givens grey, propagation-forced cells blue and conflicting digits red. Solve and
Stop share one button (also Space); closing the window stops the run.

## Browser demo

A local web page that drives the **real Python solver** (nothing is ported to
JavaScript, nothing is replayed): the grid, fitness chart and stats update live
while the GA evolves.

```bash
git clone https://github.com/VamsidharKolukuluri/Sudoku && cd Sudoku
uv sync
uv run sudoku-ga web            # prints: Sudoku GA demo running at http://127.0.0.1:8000/
# open that URL; Ctrl+C stops the server.  --port 0 picks a free port, --open opens a browser
```

![Browser demo: a hard top95 puzzle mid-run](docs/web_demo.png)

On the page: pick a puzzle set (repo instances 9x9/16x16/25x25, Norvig easy50,
top95, hardest) and a puzzle, or paste your own (81 characters with `.`/`0` for
blanks, or an `instances/` file); choose the solver (memetic GA, the three
ablations, or the exact solver), seed and time limit; press **Solve**
(<kbd>Enter</kbd>), **Stop** (<kbd>Esc</kbd>) or **Reset** (<kbd>R</kbd>);
<kbd>[</kbd>/<kbd>]</kbd> step through puzzles. Cells are coloured by origin:
**given** (grey, bold), **fixed by constraint propagation** (blue) and **filled
by the solver** (green digits); cells in a row/column/box conflict turn red.
After every GA run the server times the exact solver on the same puzzle and
shows both side by side; on easy50 #6, for example, the GA needs ~0.8 s and
1,138 generations, the exact solver 0.2 ms. Light and dark themes follow the
system (the ◐ button overrides; [dark-theme screenshot of a finished run](docs/web_demo_dark.png)). Deep links work, e.g.
`/?set=top95&i=12&solver=memetic&limit=6&autorun=1`.

**How it works.** `sudoku_ga/web.py` is standard-library `http.server` (no new
dependencies; the page is plain HTML/CSS/JS in `sudoku_ga/webstatic/`, no build
step, no CDN, works offline). Each solve runs in a worker thread; the GA's
per-generation callback stores only the *latest* state and checks a stop flag.
A Server-Sent Events stream sends that state at a fixed 30 updates/s
(coalesced, with the fitness history sent incrementally), and the page renders
at most once per animation frame, touching only cells that changed. One running
solve per browser tab (a second request gets HTTP 409), at most four in total,
and closing the tab stops its solve. The server binds to 127.0.0.1 only.

**Measured** (Apple M3 Pro, Chrome 149, top95 #12, which keeps the GA busy):

| | |
|---|---|
| Update rate on the page | 30 updates/s (server stream 30.2-32.4 events/s) |
| Latency, solver state to rendered frame | median 3-6 ms, p95 10-15 ms (in the page) |
| Latency, solver state to client receipt | median 1-2 ms, p95 7-10 ms |
| Stop to final "stopped" event | 1-8 ms on 9x9; up to ~50 ms on 25x25 (a restart is in progress) |
| First contentful paint | ~95 ms |

The stream numbers come from a Python SSE client, the page numbers from the
page's own counters (shown under "Live link"); `docs/capture_demo.py` drives
headless Chrome over the DevTools protocol to take the screenshots and read
those counters.

## GUI review (Tkinter, 2024 vs now)

Measured on top95 #12 (hard, the GA does not solve it), 5-20 s runs:

| | legacy 2024 GUI | `--gui` before review | `--gui` now |
|---|---|---|---|
| Window with grid + plot | 2.3 s | 0.6 s | 0.6 s |
| GA speed with the window open | 7.9 gen/s (9.0 headless) | 220 gen/s (1,250 headless) | 1,030 gen/s (1,210 headless) |
| UI event processing | once per generation: every ~115 ms, worst 1.9 s (re-seeding) | 44/s, worst gap 46 ms | 27/s, worst gap 68 ms |
| Start / Stop / load another puzzle | no / no / no (command-line path only) | auto-start / no / no | Solve-Stop button + Space / no |

Findings:

- **Legacy GUI**: redraws the whole matplotlib plot with markers and replots every
  generation (~16 ms each), and the grid it shows is the *last* candidate of the
  population, not the best one, so the digits on screen do not match the fitness
  label. Givens are not distinguished, there are no conflict highlights, and
  closing the window mid-run raises a Tcl error. Kept unchanged in `legacy/` as
  the historical original.
- **Current GUI, before this review**: correct colours, but it redrew the plot
  every 5 generations, which cut the GA to ~18% of its headless speed; there was
  no Stop, and closing the window mid-run silently restarted the whole GA
  headless. Fixed: redraws are now time-based (grid at most 30/s, plot at most
  4/s, unchanged cells skipped), Solve/Stop button, clean close.
- **Not fixed** (bigger than a small patch): the Tk GUI still runs the GA on the
  UI thread, so a 25x25 restart can block it for up to ~80 ms; there is no puzzle
  picker or paste box and no seed/time-limit field (command-line flags only). The
  browser demo covers these.

### Tests and lint

```bash
uv run pytest        # 32 tests: propagation soundness, GA invariants, oracle agreement, web server + streaming
uv run ruff check . && uv run ruff format --check .
```

### Reproduce the benchmark

```bash
uv run python bench/run_bench.py            # appends to bench/results/runs.csv, skips finished runs
uv run python bench/report.py               # writes summary.md and time_to_solve.png
```

## Layout

```
src/sudoku_ga/   grid.py (I/O, validity)  propagate.py  ga.py  oracle.py  cli.py  gui.py  web.py
src/sudoku_ga/webstatic/   the browser demo page (index.html, app.js, style.css)
docs/            screenshots and the scripts that make them
tests/           pytest suite
bench/           run_bench.py, report.py, results/ (raw CSV, summary, plot)
legacy/          original 2024 script (ctjacobs-derived GA) + headless wrapper
instances/       the original 15 puzzles (9x9, 16x16, 25x25)
puzzles/         Norvig's easy50 / top95 / hardest (MIT, see puzzles/README.md)
```

## Licence

MIT for everything except `legacy/sudoku_legacy.py` (see [`legacy/README.md`](legacy/README.md))
and the third-party puzzle files (see [`puzzles/README.md`](puzzles/README.md)).
