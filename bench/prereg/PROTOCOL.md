# Pre-registered replication: pheromone-guided restarts vs the ant colony

Written 2026-11-25, before any instance below was generated and before any
run of this study. This file is not edited after the first run of the
study; anything that goes differently is recorded afterwards in a
`DEVIATIONS` section of `bench/prereg/REPORT.md`.

## 1. Background and the claim under test

On 25x25 Lewis-style puzzles with given fraction p = 0.30-0.50 (20
puzzles of `puzzles/generated/test.jsonl`, 3 seeds, 30 s cap),
`h-prop-guided-restarts:u200` solved 57/60 runs at median 0.87 s, against
56/60 at 2.6 s for our Python port of the Lloyd & Amos ACS (`aco`); per
puzzle (median of 3 seeds) it was faster on 15 of the 19 puzzles where the
two differed (sign test p = 0.02). The unguided control
`h-prop-interleaved:u200` was no faster than ACO. That result was found on
the second design iteration, after looking at test results, evaluated once,
on 20 puzzles and one band, and compares Python implementations only.

This study re-tests it on fresh puzzles with the analysis fixed in
advance, and adds compiled (C++) versions of both the colony and the hybrid.

## 2. Frozen solver configurations

No solver parameter is tuned for this study. All Python solvers run the
code at the commit that contains this file (plus the additions listed in
section 3, which do not touch them).

| id in results | what | configuration |
|---|---|---|
| `aco` | Python port of the Lloyd & Amos ACS (`src/sudoku_ga/aco.py`) | published parameters: 10 ants, q0 = 0.9, rho = 0.9, xi = 0.1, tau0 = 1/c, f_BVE = 0.005 |
| `h-prop-guided-restarts:u200` | Python hybrid (`hybrid_prop.py`): propagating DFS + MRV, Luby restarts x 200 nodes, pheromone-sampled value order, equal-time ACS slices | as in the original test run; ACS parameters as `aco` |
| `h-prop-interleaved:u200` | Python control: as above but random value order (the colony runs, does not steer) | as in the original test run |
| `sat` | standard SAT encoding, CaDiCaL 1.9.5 via PySAT, child process killed at the cap (`reference.solve_sat_capped`) | defaults |
| `cpp-acs` | Lloyd & Amos's own C++ ACS: their unmodified `Board` and `SudokuAntSystem` sources (github.com/huwlloyd-mmu/sudoku_acs, commit `5181658dd674731029e7703241cfd22c3d3c936d`), compiled with `-O3`, driven by our own small `main` | their defaults (10 ants, q0 0.9, rho 0.9, evap 0.005, tau0 = 1/c) |
| `cpp-guided-restarts:u200` | our C++ implementation of the hybrid (section 3) | Luby unit 200 nodes; ACS parameters as `cpp-acs` |
| `cpp-interleaved:u200` | our C++ control: same, random value order | as above |

The Luby unit (200) is the value chosen for the Python hybrid on the
tuning set; it is reused unchanged for the C++ version, without any C++
tuning, even though a C++ DFS node and a Python DFS node are not the same
amount of work. No other solver (DFS+MRV baseline, SA, GA, ABC, DLX, ...)
is part of this study.

## 3. The C++ comparison

The Lloyd & Amos repository has no licence file, so none of its code is
copied into this repository. The repository gets only (a) a script that
fetches their code at the pinned commit and builds it outside the repo,
and (b) our own C++ sources, which include their headers and link their
unmodified `board.cpp` and `sudokuantsystem.cpp`/`sudokuant.cpp` at build
time.

* **`cpp-acs` driver** (our code): builds their `Board` for any size by
  starting from an all-blank board and calling their `Board::SetCell` for
  each given (exactly what their string constructor does; their own
  command line only parses up to 25x25), then calls their
  `SudokuAntSystem::Solve(board, cap)`. Their colony seeds itself from
  `std::random_device`, so `cpp-acs` runs are independent but not
  reproducible by seed; the `seed` column is only a replicate label. Their
  `Solve` checks the clock only every 100 cycles, so the runner also kills
  the process at cap + 10 s.
* **`cpp-guided-restarts:u200`** (our code): the same algorithm as the
  Python hybrid, on their propagation:
  * ACS: our own re-implementation of the cycle in their
    `SudokuAntSystem::Solve` (ants start at uniform random cells and move
    in lockstep over all cells; at an open cell greedy choice when
    `random() > q0`, otherwise pheromone roulette; local update
    `tau <- 0.9 tau + 0.1 tau0`; a failed (empty) cell is skipped; the
    cycle's best ant replaces the best-so-far when `c / (c - f)` exceeds the
    decayed best value; global update with the best-so-far ant every cycle;
    best-value evaporation), using their `Board` class for every ant's state
    and constraint propagation. Seeded `std::mt19937`.
  * DFS: depth-first search with MRV on their `Board` (branch on the open
    cell with the fewest candidates, ties to the lowest index; a child is a
    copy plus `SetCell`, which runs their propagation; a node with an empty
    cell is a dead end; a fully fixed board is accepted only if it passes a
    full validity check, otherwise it is a dead end). One node = one value
    tried. Every 64 nodes the clock and the cutoff are checked; a restart
    is cut off at the first check with nodes > Luby(i) x 200.
  * Value order at restart i: Efraimidis-Spirakis sampling with keys
    `-log(1-u) / tau[cell][v]` from the current pheromone (the colony does
    not run during a DFS restart). Control: uniformly random order.
  * Before each restart the colony runs cycles until its cumulative time is
    at least the DFS's cumulative time (at least one cycle in total). A
    colony cycle whose best ant fixes every cell ends the run
    (finisher = aco).
* **Timing of C++ solvers**: seconds from just before the `Board` for the
  puzzle is built (initial propagation included) to the return of the
  solve, measured inside the process (process start-up excluded, as for
  the Python solvers and SAT, which are timed in-process too). A reported
  time above the cap counts as unsolved.
* **Validation gate (before the study run; uses only the existing
  `tuning.jsonl` and `test.jsonl`, never the fresh instances):**
  1. The C++ DFS without cutoff and with ascending order agrees with
     `oracle.solve_exact` on solvability, and every grid it returns is a
     solution, on all 9x9 puzzles used by the test suite and on the
     existing 9x9/16x16 generated puzzles.
  2. Every solution returned by `cpp-acs`, `cpp-guided-restarts:u200` and
     `cpp-interleaved:u200` on the 12 tuning puzzles x 3 seeds (30 s cap)
     passes `grid.is_solution`.
  3. On the same runs the hybrid's cumulative colony time / DFS time is
     between 0.5 and 2 (the equal-time rule works), and the Luby cutoffs
     are as specified (unit test).
  4. Sanity, not tuning: our re-implemented C++ colony alone (no DFS) and
     `cpp-acs` solve the 25x25 tuning puzzles with cycle counts of the same
     order of magnitude.
  These results are recorded in `bench/prereg/ADDENDUM.md`, committed
  together with the generated instances before the first study run. The
  addendum may only record commit hashes, versions and validation results;
  it cannot change anything in this protocol. If the C++ hybrid cannot be
  made to pass the gate within a working day, the study runs without the
  three `cpp-*` hybrid solvers (`cpp-acs` alone if it works, else Python
  only), the addendum says so, and H3 is dropped from the Holm family.

## 4. Instances

Fresh Lewis-style instances from `sudoku_ga.instances.generate(n, p,
seed)` (random full grid, each cell kept with probability p), written by
`bench/prereg/make_instances.py` to `puzzles/generated/prereg.jsonl`.

* Seeds: `seed = 2 * 10**7 + n * 10**5 + round(100 p) * 100 + idx`. The
  existing sets use the prefixes 0 (test) and 1 (tuning), so no seed is
  shared; the script also asserts that no puzzle grid equals any existing
  one.
* Sets:

| set | n | p | puzzles per p | puzzles |
|---|---|---|---|---|
| **P (primary)** | 25 | 0.30, 0.35, 0.40, 0.45, 0.50 | 40 | 200 |
| E1 | 36 | 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60 | 4 | 28 |
| E2 | 49 | 0.40, 0.45, 0.50 | 2 | 6 |
| E3 | 16 | 0.30, 0.35, 0.40 | 8 | 24 |
| E3 | 25 | 0.55, 0.60 | 8 | 16 |

No instance is dropped or replaced after generation.

## 5. Runs

* Every solver in section 2 runs on every instance. Stochastic solvers
  (everything except `sat`): seeds 0-4 on P and E3, seeds 0-2 on E1 and
  E2. `sat` once per instance.
* Caps: **30 s** on P and E3; **300 s** on E1 and E2 (the longer-cap
  exploratory part).
* Run counts: P 200 x (6 x 5 + 1) = 6,200; E1 28 x (6 x 3 + 1) = 532;
  E2 6 x 19 = 114; E3 40 x 31 = 1,240. Total 8,086 runs.
* Execution: `bench/prereg/run_prereg.py` (reusing `bench/large/run_large.py`'s
  worker), 4 worker processes, one run per process at a time, each run's job
  order shuffled with `random.Random(20261125)`. Phase P runs first (its own
  shuffled list), then E3, then E1 + E2 together. Results go to
  `bench/results/prereg_runs.csv`, one row per run; the runner is resumable.
* Every claimed solution is re-checked with `grid.is_solution` against the
  puzzle; `solved = 1` only if that passes.
* Machine: Apple M3 Pro (11 cores), macOS, Python 3.12, Apple clang. The
  machine is not dedicated (the owner's desktop session, possibly a demo web
  server). Load average, CPU model, OS and versions are logged at the start
  and every 60 s to `bench/results/prereg_machine.log`.
* Time budget from the existing timings: expected about 12 h of wall clock,
  worst case (every run hitting its cap) about 28 h. The study is not cut
  short for time; if it must be stopped, that is a deviation and the
  analysis uses only complete phases.

## 6. Hypotheses and tests

Unit of analysis: the puzzle. For each puzzle and stochastic solver, the
**per-puzzle TTS** is the median of its runs' times-to-solve, where an
unsolved run has TTS = +inf; with 5 runs this is the 3rd smallest value
(`np.quantile(..., 0.5, method="inverted_cdf")`), so it is finite iff at
least 3 of 5 runs solved. For `sat` it is its single run's TTS.

Paired comparison of solvers A vs B on a set: for each puzzle, A wins if
its per-puzzle TTS is smaller, B wins if larger, a tie (equal values, in
practice both +inf) is dropped. Test: two-sided exact binomial sign test
on the wins (p0 = 0.5).

| id | role | comparison | set |
|---|---|---|---|
| **H1** | **primary** | `h-prop-guided-restarts:u200` vs `aco` | P |
| H2 | secondary | `h-prop-guided-restarts:u200` vs `h-prop-interleaved:u200` | P |
| H3 | secondary (compiled) | `cpp-guided-restarts:u200` vs `cpp-acs` | P |

Holm-Bonferroni correction across H1-H3 at family-wise alpha = 0.05
(H1-H2 only if H3 is dropped under section 3).

**Decision rule for the claim.** The claim "on 25x25 puzzles with
p = 0.30-0.50, pheromone-guided restarts on a propagating DFS have lower
per-puzzle median time-to-solve than the ant colony alone" is supported in
Python if H1 is rejected after Holm with the hybrid winning the majority of
non-tied puzzles; it is supported for compiled code if H3 is too. If H1 is
not rejected, the README says the earlier result did not replicate. If H1
is rejected in the other direction, it says the colony is faster. H2
decides whether the effect is attributable to the guidance (as opposed to
running the colony alongside a restart DFS).

**Effect sizes reported with each test** (all bootstrap intervals: 95%,
percentile, 10,000 resamples of puzzles with a fixed RNG seed, so
correlated runs of one puzzle stay together):
* wins / losses / ties and the sign-test p (raw and Holm-adjusted);
* median over puzzles of log2(TTS_A / TTS_B), using only puzzles where both
  are finite, with a bootstrap CI, reported as a speed ratio;
* for each solver: solved runs / runs with a Wilson 95% interval, and the
  pooled median TTS over all runs (inverted_cdf, unsolved = +inf) with a
  puzzle-cluster bootstrap CI.

**Supporting analyses (declared, not part of the decision):**
* Wilcoxon signed-rank test on log10 per-puzzle TTS with +inf replaced by
  log10(2 x cap) (all puzzles, zero differences dropped);
* H1-H3 separately for each p of set P (descriptive, no correction);
* H1-H3 with every time re-censored at 10 s (robustness to the cap);
* finisher share (colony vs DFS) among solved hybrid runs.

**Descriptive comparisons (no tests):** `sat` against every solver on P;
Python vs C++ for each algorithm (speed ratio of per-puzzle TTS);
`cpp-acs` vs our Python `aco`.

**Exploratory (labelled as such, no claims beyond the sets):** the same
pairwise comparisons, success rates and medians on E1, E2 (300 s cap) and
E3, with uncorrected sign-test p-values.

## 7. What will be reported

`bench/prereg/analyze.py` (committed before the study run, see the
addendum) writes `bench/results/prereg_summary.md` with: the H1-H3 table
(wins/losses/ties, raw and Holm-adjusted p, decision, speed ratio with CI);
per-solver success and median-TTS tables for every set and p; the
supporting and descriptive analyses above; machine and load summary; and
counts of runs, instances and any re-validation failures. If the script
and this protocol disagree, this protocol wins and the disagreement is a
deviation. The README section "Can a randomized solver beat the exact
one?" gets a sub-section with the primary result and its pre-registered
test outcome, the secondary and exploratory results labelled as such, the
deviations, and the SAT and compiled-ACS comparisons, with the claim worded
as the evidence supports, whichever way it comes out. Existing results
files (`bench/results/large_*`, `runs.csv`, `summary.md`, plots) are not
changed.
