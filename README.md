# sudoku-ga: a memetic genetic algorithm for Sudoku

A numpy-vectorised **memetic (hybrid) genetic algorithm** for Sudoku (9x9, 16x16,
25x25): constraint propagation shrinks the search space, a permutation encoding
makes one constraint family impossible to violate, and a cheap local search polishes
the elites. It ships with an exact solver used as a correctness oracle, a
benchmark against this repository's original GA, ablations, a Tkinter viewer
with a live Fitness-vs-Generation plot, and a local **browser demo** that streams
the running solver to a web page in real time (`uv run sudoku-ga web`).
It also ports the ant colony of Lloyd & Amos, Lewis's simulated annealing and an
artificial bee colony, adds hybrids of the exact solver with the ant colony, and
benchmarks all of them on generated puzzles up to 49x49.

> **Scope, honestly.** A GA is not a good way to solve Sudoku. The ~85-line exact
> solver in `oracle.py` solves every benchmark puzzle in at most 0.13 s; the GA
> solves easy puzzles but under a quarter of runs on hard ones (7/30 on top95). This project is a study of how far
> problem-specific design (propagation, encoding, local search) moves a
> metaheuristic on a constraint-satisfaction problem, measured rigorously.
>
> **Large puzzles are different.** On generated 25x25 puzzles with 30-50% of
> cells given, the ant colony of Lloyd & Amos (reimplemented here) solves 56/60 runs
> in a median 2.6 s while this exact DFS + MRV solves 0/20 within 30 s; a SAT
> solver still beats both. See
> [Can a randomized solver beat the exact one?](#can-a-randomized-solver-beat-the-exact-one)

## History

The first version of this repo (Feb 2024, now in [`legacy/`](legacy/)) was a Tkinter
front-end around a GA **adapted from
[ctjacobs/sudoku-genetic-algorithm](https://github.com/ctjacobs/sudoku-genetic-algorithm)**
(Copyright (c) 2009, 2017 Christian Thomas Jacobs). In Nov 2026 I rewrote the
solver from scratch as the `sudoku_ga` package below. The legacy script is kept
only as the benchmark baseline. Because the upstream repository has no licence,
its code is not stored here: [`legacy/build_legacy.py`](legacy/build_legacy.py)
downloads it at a pinned commit and rebuilds the 2024 script byte-for-byte
(sha256-checked) from a recipe that holds only this repo's additions; the
benchmark does this on first use.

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

## Can a randomized solver beat the exact one?

On standard 9x9 puzzles, no: the exact solver needs at most 0.13 s on every
benchmark puzzle (see above). The interesting question is large grids
(25x25 and up) in the "phase transition" range of given-cell fractions, where
plain backtracking can blow up. This section compares this repository's exact
baseline, the ~85-line **DFS + MRV** of `oracle.py` (unchanged apart from a
higher recursion limit, which 36x36+ grids need), with randomized solvers from
the literature and with hybrids of the two (mostly known combinations; see "Prior art").

### Solvers

| id | What | Source |
|---|---|---|
| `dfs-mrv` | **Exact baseline**: depth-first search, bitmask domains, minimum-remaining-values branching, no propagation (`oracle.py`) | this repo |
| `aco` | Ant Colony System with constraint propagation after every assignment, best-value evaporation; 10 ants, q0 = 0.9, rho = 0.9, xi = 0.1, tau0 = 1/c, f_BVE = 0.005 (`aco.py`) | Lloyd & Amos [1], reimplemented in Python (behaviour checked against their C++ code; none of it copied) |
| `sa` | Simulated annealing on box permutations, cost = missing digits in rows + columns, t0 = std. dev. of 100 random moves, alpha = 0.99, chain length = (free cells)^2, reheat with a new random solution after 20 non-improving chains, singles preprocessing (`sa.py`) | Lewis [2], preprocessing from [3] |
| `abc` | Standard artificial bee colony on the same encoding (`abc_bee.py`) | in the spirit of Pacurib et al. [4]; that paper could not be read, so not a verified reproduction |
| `memetic` | this repository's memetic GA (`ga.py`) | this repo |
| `h-*` | hybrids, see "Phase 2" below (`hybrid.py`, `hybrid_prop.py`) | new combinations of known ideas |
| `dfs-prop`, `dlx`, `sat` | stronger exact solvers, **context only**: DFS + MRV + naked/hidden singles after every assignment; Knuth's Algorithm X (exact cover, pure Python); the standard SAT encoding solved by CaDiCaL 1.9.5 via PySAT (compiled C++) (`reference.py`) | |

Two details of the ports that differ from a casual reading of the papers:
in Lloyd & Amos's paper *and* code an ant chooses greedily when
`random() > q0`, so with q0 = 0.9 nine choices in ten are pheromone-weighted
roulette (we follow the reference); and Lewis does not define "no improvement
for 20 Markov chains" precisely: we count consecutive chains whose final cost
is not below the previous chain's (comparing with the best cost instead reheats
before the temperature ever falls, and SA then fails even easy puzzles).

### Instances

Lewis-style [2]: a random full grid (randomised exact search with
propagation and restarts), then every cell is kept as a given with
probability p. Sizes 9x9 (p = 0.30/0.40/0.50, 4 puzzles each), 16x16, 25x25
and 36x36 (p = 0.30, 0.35, ..., 0.60, 4 puzzles each) and 49x49 (p =
0.40/0.45/0.50, 2 each): **102 puzzles** in
[`puzzles/generated/test.jsonl`](puzzles/generated/test.jsonl), with seeds,
reproducible by `bench/large/make_instances.py`. They can have several
solutions; any valid completion counts, and every claimed solution is
re-checked independently (`grid.is_solution`). A disjoint set of 12 puzzles
(`tuning.jsonl`, 25x25 and 36x36 at p = 0.40/0.45) was used to choose the
hybrids' hyper-parameters; ACO, SA and ABC use the published parameters,
untuned.

### Phase 2: hybrids that keep the exact solver complete

Each hybrid is the baseline's own DFS + MRV (same bitmask state, same MRV
scan, `hybrid.ordered_dfs` reproduces the baseline's node count exactly when
the order is ascending), so it stays complete; only the value order and the
restart policy change, and the ant colony is used as a source of guidance:

| id | what changes | question it answers |
|---|---|---|
| `h-guided` | 80 ACS cycles, then one DFS whose value order at every cell is descending pheromone | does pheromone *guidance* alone help the DFS? |
| `h-restarts` | random value order, restarts at Luby(i) x 200 nodes | do *restarts* alone help (heavy tails)? |
| `h-guided-restarts` | Luby restarts; between restarts the ACS runs for as long as the DFS has; each restart orders values by a pheromone-weighted random permutation | guidance + restarts |
| `h-portfolio` | the unmodified baseline and the ACS race in two threads (one core, GIL time-slicing); no sharing | is any win just "run ACO too"? |
| `h-portfolio-shared` | the ACS and the restart DFS race in two threads; the DFS reads the colony's *live* pheromone at each restart | portfolio + live sharing |
| `h-prop-restarts`, `h-prop-guided-restarts` | the same restart loop on DFS + MRV *with* singles propagation (`hybrid_prop.py`) | do restarts/guidance help once propagation is present? |

Hyper-parameters (Luby unit 200 / 2,000 / 20,000 nodes; warm-up 5 / 20 / 80
cycles) were chosen on the 12 tuning puzzles only
([`large_tuning.csv`](bench/results/large_tuning.csv)), one seed, 30 s.

**Prior art** (searched before implementing; see references): pheromone as
the value-ordering heuristic of a complete search is known: Khichane,
Albert & Solnon [11] learn pheromone with ACO and then use it to order values
in a complete, restart-based CP search, and Jafari & Mouhoub [12] order
values for MAC backtracking by ACO pheromone. Randomised restarts against
heavy-tailed backtracking runtimes, including on quasigroup (Latin square)
completion, are Gomes et al. [6, 7] with Luby's universal schedule [8];
algorithm portfolios are Gomes & Selman [9]. So (a) guidance and (b)
restarts are known combinations, and we claim no novelty for them; what we
did not find in the literature is their evaluation on Sudoku against the
Lloyd & Amos colony, and, to our knowledge, a portfolio in which an exact
DFS reads a *concurrently evolving* pheromone table (our `h-portfolio-shared`).
That search was not exhaustive.

### Results

All numbers come from [`bench/results/large_test.csv`](bench/results/large_test.csv)
(one row per run) via `bench/large/report_large.py`; per-(size, p) tables with
95% Wilson intervals for success and bootstrap intervals for median / p90
time-to-solve are in [`large_summary.md`](bench/results/large_summary.md).
**Setup:** 30 s wall-clock cap per run, Apple M3 Pro, Python 3.12, four runs
in parallel (one process each, job order shuffled so no solver is pinned to
the efficiency cores). Deterministic solvers run once per puzzle; ACO, SA and
the hybrids with seeds 0-2; the GA and ABC with seeds 0-1. Time-to-solve
(TTS) counts an unsolved run as infinite, so a median of ">30" means at most
half the runs were solved.

Solved runs / runs (median TTS in seconds), pooled over the puzzles of each
region:

| size, given fraction p | **Exact baseline DFS+MRV** | ACO [1] | SA [2] | memetic GA | ABC | best hybrid | *ref* DFS+singles | *ref* DLX | *ref* SAT |
|---|---|---|---|---|---|---|---|---|---|
| 9x9, 0.30-0.50 | 12/12 (0.0001) | 36/36 (0.0006) | 36/36 (0.0008) | 24/24 (0.004) | 23/24 (0.002) | 36/36 (0.0002, restarts) | 12/12 (0.0004) | 12/12 (0.001) | 12/12 (0.004) |
| 16x16, 0.30-0.40 | 6/12 (0.28) | **36/36 (0.013)** | 36/36 (5.9) | 0/24 | 0/24 | 36/36 (0.011, guided-restarts) | 12/12 (0.003) | 11/12 (0.012) | 12/12 (0.04) |
| 16x16, 0.45-0.60 | 16/16 (0.0005) | 48/48 (0.002) | 48/48 (0.002) | 28/32 (0.007) | 26/32 (0.004) | 48/48 (0.0005, restarts) | 16/16 (0.002) | 16/16 (0.006) | 16/16 (0.04) |
| 25x25, 0.30-0.50 | 0/20 (>30) | **56/60 (2.6)** | 3/60 | 0/40 | 0/40 | 52/60 (5.0, portfolio-shared) | 6/20 | 7/20 | 20/20 (0.32) |
| 25x25, 0.55-0.60 | 8/8 (0.001) | 24/24 (0.008) | 24/24 (0.004) | 16/16 (0.011) | 16/16 (0.009) | 24/24 (0.004, restarts) | 8/8 (0.007) | 8/8 (0.03) | 8/8 (0.30) |
| 36x36, 0.30 | 0/4 | 2/12 | 0/12 | 0/8 | 0/8 | 1/12 | 0/4 | 0/4 | 4/4 (1.5) |
| 36x36, 0.35-0.50 | 0/16 | 0/48 | 0/48 | 0/32 | 0/32 | 0/48 | 0/16 | 0/16 | 12/16 (1.8) |
| 36x36, 0.55 | 0/4 | **10/12 (1.5)** | 0/12 | 0/8 | 0/8 | 10/12 (3.2) | 2/4 (12) | 0/4 | 4/4 (1.4) |
| 36x36, 0.60 | 3/4 (0.96) | 12/12 (0.023) | 12/12 (0.014) | 8/8 (0.03) | 8/8 (0.025) | 12/12 (0.023) | 4/4 (0.021) | 4/4 (0.11) | 4/4 (1.3) |
| 49x49, 0.40-0.50 | 0/6 | 0/18 | 0/18 | 0/12 | 0/12 | 0/18 | 0/6 | 0/6 | 4/6 (8.7) |

![Share of runs solved within 30 s vs given fraction, per size](bench/results/large_success.png)

### Verdict

**Where a randomized method beats this DFS+MRV baseline:**

- **25x25 at p = 0.30-0.50**: the Lloyd & Amos ant colony solves 56 of 60
  runs (95% CI 84-97%), median 2.6 s; the baseline solves none of the 20
  puzzles in 30 s (CI 0-16%). Per puzzle: of the 20 the baseline fails, ACO
  solves 19 in at least one seed and 18 in all three. This is the clearest
  win and it reproduces the shape of Lloyd & Amos's result (their 25x25
  difficulty peak is at about 45% givens; our Python implementation with a 30 s cap
  instead of their C++ with 120 s).
- **36x36 at p = 0.55** (ACO 10/12 vs 0/4) and, weakly, **p = 0.30** (2/12 vs
  0/4).
- **16x16 at p = 0.30-0.40**: ACO 36/36 (median 0.013 s) and SA 36/36 (5.9 s)
  vs the baseline's 6/12. Here plain Luby restarts of the baseline itself
  (`h-restarts`, still exact) also reach 36/36: the baseline's failures at
  this size are heavy-tailed runs, not a hard search space.

**Where it does not:** everything 9x9; every grid with p >= 0.55 except
36x36 at 0.55 (the baseline is as fast or faster, in milliseconds); and the
hard middle of 36x36 (p = 0.35-0.50) and all of 49x49, where *no* Python
solver here, randomized or exact, finishes in 30 s. SA, the GA and ABC never
beat ACO anywhere; the GA and ABC are the weakest methods tested.

**Against stronger exact solvers the win shrinks or disappears.** Adding
naked/hidden-singles propagation to the same DFS (`dfs-prop`, still pure
Python) recovers part of the gap (25x25 low p: 6/20), Algorithm X 7/20, and a
SAT solver (CaDiCaL, compiled C++, so not like-for-like) solves all 20 in
about 0.3 s, plus 36x36 and 49x49 instances nothing else touches. It fails
only on 36x36 and 49x49 at p = 0.50 (0/4, 0/2 in 30 s). So: ACO beats *this*
DFS+MRV baseline (and our pure-Python DLX and DFS+singles) on large puzzles
near the phase transition; it does not beat exact solving in general.

**Hybrids (phase 2):**

- *Restarts alone* (`h-restarts`) is the one hybrid ingredient that helps the
  baseline by itself: 16x16 p <= 0.40 goes from 6/12 to 36/36 runs. It does
  nothing on 25x25 at p <= 0.50 (0/60): at that size the plain DFS fails
  within any cutoff, not just on unlucky runs.
- *Guidance alone* (`h-guided`: 80 colony cycles, then a pheromone-ordered
  DFS) is real but small: in 9 runs the guided DFS solved a 25x25 puzzle the
  baseline cannot, but overall it is worse than the colony alone (32/60 vs
  56/60 on 25x25 low p) because once the DFS starts the colony stops.
- *Guidance + restarts*, the *plain portfolio* and the *shared-pheromone
  portfolio* all land at 52/60 there, with about twice ACO's median time; in
  97-100% of their solved runs on 25x25 and larger the colony, not the DFS,
  found the solution. Sharing live pheromone made no measurable difference over the
  plain portfolio (52/60 vs 52/60; 36x36 p = 0.55: 10/12 vs 10/12).
- No hybrid solved more runs than ACO alone in any region, and wherever ACO
  needed more than a few milliseconds the hybrids took about twice its median
  time (the cost of splitting one core between colony and search).

In short: on top of the baseline's own (non-propagating) DFS the hybrids are
complete and inherit most of ACO's win, but the win comes from the colony;
we found no synergy there. On top of a propagating DFS (follow-up below),
pheromone guidance plus restarts was faster than the colony alone on 25x25
puzzles near the phase transition, a modest, single-region result; a
pre-registered replication on 200 fresh puzzles (below) confirmed it, in
Python and in compiled C++, but mainly at 30-40% givens.

#### Follow-up: restarts and guidance on a *propagating* DFS

The phase-2 hybrids keep the baseline's search engine, which has no
propagation; at 25x25 that engine fails whatever its value order. After
seeing that (so this is a second design iteration, decided after looking at
test results, and evaluated once), we ran the same restart loop on DFS + MRV
with naked/hidden-singles propagation (`hybrid_prop.py`, the `dfs-prop`
engine): `h-prop-restarts` (random order, Luby x 2,000 nodes),
`h-prop-guided-restarts` (pheromone-sampled order plus equal-time colony
slices, Luby x 200) and, as a control, `h-prop-interleaved` (the same colony
slices, but random value order, so the colony runs but does not steer). Units
were again picked on the tuning set only.

| size, p | DFS+MRV (baseline) | DFS+singles | ACO | prop-restarts | prop-interleaved (control) | **prop-guided-restarts** |
|---|---|---|---|---|---|---|
| 16x16, 0.30-0.40 | 6/12 (0.28) | 12/12 (0.003) | 36/36 (0.013) | 36/36 (0.003) | 36/36 (0.010) | 36/36 (0.010) |
| 25x25, 0.30-0.50 | 0/20 | 6/20 | 56/60 (2.6) | 44/60 (2.9) | 53/60 (1.1) | **57/60 (0.87)** |
| 36x36, 0.30 | 0/4 | 0/4 | 2/12 | 4/12 | 6/12 (28) | 4/12 |
| 36x36, 0.35-0.50 | 0/16 | 0/16 | 0/48 | 2/48 | 0/48 | 1/48 |
| 36x36, 0.55 | 0/4 | 2/4 (12) | 10/12 (1.5) | 2/12 | 10/12 (3.2) | 10/12 (3.1) |
| 49x49, 0.40-0.50 | 0/6 | 0/6 | 0/18 | 0/18 | 0/18 | 0/18 |

On 25x25 at p = 0.30-0.50 the pheromone-guided propagating restart search
solves 57/60 runs with a median of 0.87 s (95% bootstrap CI 0.32-1.78 s),
against 2.6 s (1.70-3.33 s) for the colony alone. Per puzzle (median over
3 seeds) it is faster than ACO on 15 of the 19 puzzles where they differ
(sign test p = 0.02) and faster than the unguided control on 15 of 19 (p =
0.02), while the control is no faster than ACO (10 vs 9, p = 1.0). In 47 of
its 57 solved runs the DFS, not the colony, found the solution (control: 30
of 53). So here the colony's pheromone does steer the exact search to
solutions sooner than either part alone: the only synergy we measured. It is
limited: one size and density band, 20 puzzles, found on the second design
iteration; at 36x36 p = 0.55 the same hybrid is about 2x *slower* than ACO
(3.1 vs 1.5 s), and nothing changes the 36x36 middle band or 49x49. A SAT
solver still solves all 20 of those 25x25 puzzles in about 0.3 s.

#### Pre-registered replication on fresh puzzles, with compiled versions

Because the follow-up result above was found after looking at test data,
it was re-tested under a protocol fixed in advance:
[`bench/prereg/PROTOCOL.md`](bench/prereg/PROTOCOL.md), pushed (commit
`0eb95f4`, 2026-11-25 20:19 +05:30) before any new instance was generated
or any run started; frozen solver settings, fresh instance seeds, sample
sizes, caps, the test, the Holm correction and what to report were all in
it. The validation of the C++ code and the exact commit that ran (`632536f`)
are in [`ADDENDUM.md`](bench/prereg/ADDENDUM.md), committed before the run.

**Compiled comparison.** Lloyd & Amos's repository has no licence, so none
of their code is in this repo: [`cpp/build.sh`](cpp/build.sh) fetches it at
a pinned commit and builds it elsewhere, and our own
[`cpp/acs_hybrid.cpp`](cpp/acs_hybrid.cpp) links their unmodified `Board`
(propagation) and `SudokuAntSystem` (their ACS, `cpp-acs`) and implements the
same guided-restarts hybrid and unguided control on *their* propagation, so
the C++ colony and the C++ hybrid are like-for-like. No parameter was tuned
for this study (the C++ hybrid reuses Luby unit 200 unchanged).

**Design.** 274 fresh puzzles; primary set P = 200 puzzles, 25x25, p =
0.30/0.35/0.40/0.45/0.50 (40 each), 5 runs per stochastic solver, 30 s cap.
Per-puzzle TTS = median of the 5 runs (unsolved = +inf); paired two-sided
sign test per puzzle; Holm across H1 (Python hybrid vs Python ACO,
primary), H2 (Python hybrid vs unguided control) and H3 (C++ hybrid vs
Lloyd & Amos's C++ ACS). Exploratory: 36x36 (28 puzzles) and 49x49 (6) at a
300 s cap, 16x16 low p and 25x25 high p at 30 s. 8,086 runs in 9.4 h, 4
workers, on a machine also in desktop use (load average median 5.6 on 11
cores); every claimed solution re-checked, none invalid. Full tables:
[`prereg_summary.md`](bench/results/prereg_summary.md); raw runs
[`prereg_runs.csv`](bench/results/prereg_runs.csv).

| id | comparison (set P) | puzzles won A / B / tied | sign test p | Holm p | speed ratio [95% CI] |
|---|---|---|---|---|---|
| **H1** (primary) | Python guided-restarts vs Python ACO | **133 / 67 / 0** | 3.5e-6 | **3.5e-6** | 1.75x [1.22, 2.44] |
| H2 | Python guided-restarts vs unguided control | 161 / 38 / 1 | 3.2e-19 | 9.7e-19 | 1.44x [1.24, 1.61] |
| H3 | C++ guided-restarts vs Lloyd & Amos C++ ACS | 134 / 64 / 2 | 7.3e-7 | 1.5e-6 | 1.92x [1.38, 2.31] |

Speed ratio = median over puzzles (both solved) of B's TTS / A's TTS, with a
bootstrap CI over puzzles. All three null hypotheses are rejected; the
declared Wilcoxon test and re-censoring at 10 s agree. Pooled median TTS on
P (puzzle-cluster bootstrap CI): Python ACO 2.07 s [1.78, 2.39], Python
hybrid 0.74 s [0.54, 0.96], Python control 1.39 s; C++ ACS 0.62 s [0.54,
0.71], C++ hybrid 0.25 s [0.18, 0.36], C++ control 0.47 s; SAT 0.33 s
[0.32, 0.33]. Success 943-968 of 1,000 runs for every colony/hybrid, SAT
200/200.

**But the effect depends on the given fraction** (declared per-p
breakdown, uncorrected): the Python hybrid beats ACO on 40/40 puzzles at
p = 0.30 (7.9x), 38/40 at 0.35 (4.1x) and 28/40 at 0.40 (1.7x); at
**p = 0.45 the colony alone is faster** (29 of 40 puzzles, p = 0.006; C++:
22 vs 18, n.s.) and at 0.50 there is no difference. The DFS, not the colony,
found the solution in 692 of 968 solved Python-hybrid runs (unguided control:
495 of 951), and the unguided control is again no faster than the colony
alone (94 vs 105 puzzles; C++ 105 vs 93), so the gain comes from the
pheromone guidance, not from running a restart search beside the colony.

**Exploratory.** 16x16 p <= 0.40: everything is in milliseconds; the hybrid
is slightly faster (1.2x Python, 1.6x C++). 25x25 p >= 0.55: no difference.
36x36 at 300 s: no colony or hybrid solves p = 0.40-0.50 (C++ ACS 3 of 12
runs at 0.40), hybrid vs colony is not significant (Python 5 vs 9 puzzles,
C++ 9 vs 7), and at p = 0.55 the colony is about 2x faster; 49x49: nothing
but SAT solves any (4 of 6). **SAT** (CaDiCaL, compiled): faster than every
Python solver on P (beats the Python hybrid on 133 of 200 puzzles), level
with the C++ hybrid (96 vs 104 puzzles, ratio 0.81x [0.58, 1.15]), and it
alone solves every 36x36 puzzle (at most ~9 s median per p).

**Claim, as supported.** On fresh 25x25 Lewis-style puzzles with 30-50%
givens, pheromone-guided Luby restarts on a propagating DFS had a lower
per-puzzle median time-to-solve than the Lloyd & Amos ant colony alone on
about two thirds of the puzzles, in Python (133 of 200, 1.75x) and with both
compiled on the same propagation code (134 of 200, 1.9x); the guidance is
what helps. The advantage is concentrated at 30-40% givens, reverses at
45%, and does not extend to 36x36 or 49x49; a standard SAT solver is as fast
as the compiled hybrid here and much stronger on larger grids.

**Deviations from the protocol** (all minor; none changed a test or a
decision):
1. Validation gate item 4 asked for colony cycle counts; their `Solve` does
   not expose them, so it was checked as time-to-solve (recorded before the
   run in the addendum).
2. Gate item 3 (colony/DFS time ratio 0.5-2) was applied to the 69 of 72
   hybrid runs with >= 10 restarts (decided before the run; all 69 within
   0.76-1.01).
3. On E1-E3, `analyze.py` reports the H1-H3 pairs, not every descriptive
   pair; success/median tables cover all solvers.
4. The set-P results were analysed with the committed, unchanged script
   after phases P and E3 finished, while E1/E2 were still running.
5. The SAT wrapper does not report kills, so `killed` is 0 for the two
   49x49 SAT runs that hit the cap (they count as unsolved).
6. The protocol said deviations would go in `bench/prereg/REPORT.md`; they
   are here instead.
7. Wall clock 9.4 h against an expected ~12 h; nothing was cut short.

### References

Checked against the publisher/Crossref record and, where marked, the full text.

1. H. Lloyd and M. Amos, "Solving Sudoku With Ant Colony Optimization," *IEEE Transactions on Games* 12(3):302-311, 2020. [doi:10.1109/TG.2019.2942773](https://doi.org/10.1109/TG.2019.2942773); preprint [arXiv:1805.03545](https://arxiv.org/abs/1805.03545); code [github.com/huwlloyd-mmu/sudoku_acs](https://github.com/huwlloyd-mmu/sudoku_acs) (full text and code read).
2. R. Lewis, "Metaheuristics can solve sudoku puzzles," *Journal of Heuristics* 13(4):387-401, 2007. [doi:10.1007/s10732-007-9012-8](https://doi.org/10.1007/s10732-007-9012-8) (full text read).
3. R. Lewis, "On the Combination of Constraint Programming and Stochastic Search: The Sudoku Case," *Hybrid Metaheuristics (HM 2007)*, LNCS 4771, pp. 96-107, 2007. [doi:10.1007/978-3-540-75514-2_8](https://doi.org/10.1007/978-3-540-75514-2_8) (full text read).
4. J. A. Pacurib, G. M. M. Seno and J. P. T. Yusiong, "Solving Sudoku Puzzles Using Improved Artificial Bee Colony Algorithm," *4th Int. Conf. on Innovative Computing, Information and Control (ICICIC 2009)*, pp. 885-888. [doi:10.1109/ICICIC.2009.334](https://doi.org/10.1109/ICICIC.2009.334) (citation only; the full text was not accessible, so our ABC is not a verified reproduction).
5. N. Musliu and F. Winter, "A Hybrid Approach for the Sudoku Problem: Using Constraint Programming in Iterated Local Search," *IEEE Intelligent Systems* 32(2):52-62, 2017. [doi:10.1109/MIS.2017.29](https://doi.org/10.1109/MIS.2017.29) (citation only).
6. C. P. Gomes, B. Selman, N. Crato and H. Kautz, "Heavy-Tailed Phenomena in Satisfiability and Constraint Satisfaction Problems," *J. Automated Reasoning* 24(1-2):67-100, 2000. [doi:10.1023/A:1006314320276](https://doi.org/10.1023/A:1006314320276).
7. C. P. Gomes, B. Selman and H. Kautz, "Boosting Combinatorial Search Through Randomization," *AAAI-98*, pp. 431-437.
8. M. Luby, A. Sinclair and D. Zuckerman, "Optimal Speedup of Las Vegas Algorithms," *Information Processing Letters* 47(4):173-180, 1993. [doi:10.1016/0020-0190(93)90029-9](https://doi.org/10.1016/0020-0190(93)90029-9).
9. C. P. Gomes and B. Selman, "Algorithm Portfolios," *Artificial Intelligence* 126:43-62, 2001. [doi:10.1016/S0004-3702(00)00081-3](https://doi.org/10.1016/S0004-3702(00)00081-3).
10. C. Solnon, "Ants Can Solve Constraint Satisfaction Problems," *IEEE Trans. Evolutionary Computation* 6(4):347-357, 2002. [doi:10.1109/TEVC.2002.802449](https://doi.org/10.1109/TEVC.2002.802449).
11. M. Khichane, P. Albert and C. Solnon, "Strong Combination of Ant Colony Optimization with Constraint Programming Optimization," *CPAIOR 2010*, LNCS 6140, pp. 232-245. [doi:10.1007/978-3-642-13520-0_26](https://doi.org/10.1007/978-3-642-13520-0_26) (content checked via the authors' JFPC 2010 companion paper).
12. M. Jafari and M. Mouhoub, "Heuristic Techniques for Variable and Value Ordering in CSPs," *GECCO 2011*, pp. 457-464. [doi:10.1145/2001576.2001640](https://doi.org/10.1145/2001576.2001640).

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
uv run sudoku-ga solve puzzles/top95.txt --index 12 --solver aco   # or oracle, sa, abc, h-guided-restarts, ...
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
top95, hardest, and the generated 16x16 to 49x49 puzzles of the large-puzzle
benchmark) and a puzzle, or paste your own (81 characters with `.`/`0` for
blanks, or an `instances/` file); choose the solver (memetic GA, the three
ablations, ant colony, simulated annealing, bee colony, four DFS/ACO hybrids,
or the "Exact baseline (backtracking DFS + MRV)"), seed and time limit; press **Solve**
(<kbd>Enter</kbd>), **Stop** (<kbd>Esc</kbd>) or **Reset** (<kbd>R</kbd>);
<kbd>[</kbd>/<kbd>]</kbd> step through puzzles. Cells are coloured by origin:
**given** (grey, bold), **fixed by constraint propagation** (blue) and **filled
by the solver** (green digits); cells in a row/column/box conflict turn red.
After every run the server times the exact baseline on the same puzzle (capped
at 10 s; the finished grid is shown meanwhile) and shows both side by side; on easy50 #6, for example, the GA needs ~0.8 s and
1,138 generations, the exact solver 0.2 ms. Light and dark themes follow the
system (the ◐ button overrides; [dark-theme screenshot of a finished run](docs/web_demo_dark.png)). The ant colony streams its first ant mid-cycle, so
large grids update live too ([36x36 screenshot](docs/web_demo_large.png): 30
updates/s, median 11 ms solver-state-to-screen on that run); Stop ends any
solver within milliseconds, including mid-cycle on 49x49 (tested). Deep links work, e.g.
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
uv run --group bench pytest   # 77 tests: propagation, GA, ACO/SA/ABC, hybrids, references, oracle, web server + streaming
uv run ruff check . && uv run ruff format --check .
```

### Reproduce the benchmark

```bash
uv run python bench/run_bench.py            # appends to bench/results/runs.csv, skips finished runs
uv run python bench/report.py               # writes summary.md and time_to_solve.png
```

Large-puzzle benchmark (about 3.5 hours on 4 cores; resumable):

```bash
uv sync --group bench                                   # adds PySAT for the SAT reference
uv run python bench/large/make_instances.py             # regenerates puzzles/generated/*.jsonl (identical)
uv run --group bench python bench/large/run_large.py --set test --seeds 0 1 2 \
    --solvers dfs-mrv aco sa h-guided-restarts ...      # appends to bench/results/large_test.csv
uv run python bench/large/report_large.py               # large_summary.md and large_success.png
```

## Layout

```
src/sudoku_ga/   grid.py (I/O, validity)  propagate.py  ga.py  oracle.py  cli.py  gui.py  web.py
                 cpboard.py (incremental propagation)  aco.py  sa.py  abc_bee.py  hybrid.py
                 hybrid_prop.py  reference.py (DLX, DFS+singles, SAT)  instances.py  registry.py
src/sudoku_ga/webstatic/   the browser demo page (index.html, app.js, style.css)
docs/            screenshots and the scripts that make them
tests/           pytest suite
bench/           run_bench.py, report.py, results/ (raw CSV, summary, plot)
bench/large/     make_instances.py, run_large.py, report_large.py (large-puzzle benchmark)
legacy/          rebuilds the original 2024 script (ctjacobs-derived GA, fetched, not stored) + headless wrapper
instances/       the original 15 puzzles (9x9, 16x16, 25x25)
puzzles/         Norvig's easy50 / top95 / hardest (MIT, see puzzles/README.md); generated/ large instances
```

## Licence

MIT for everything in this repository except the third-party puzzle files (see
[`puzzles/README.md`](puzzles/README.md)) and the lines of
`legacy/sudoku_legacy.recipe.json` that are 2024 edits of the upstream GA (see
[`legacy/README.md`](legacy/README.md)).
