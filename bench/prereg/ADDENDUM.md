# Addendum to PROTOCOL.md (written before the first study run)

As allowed by PROTOCOL.md section 3, this file only records what was built,
versions and the validation gate. It changes nothing in the protocol.

* Protocol commit: `0eb95f4` (2026-11-25 20:19 +05:30, pushed to GitHub
  before any instance was generated or any study run started).
* Code used for the study: the commit that adds this file. It adds
  `cpp/acs_hybrid.cpp` (our C++ driver and hybrid), `cpp/build.sh` (fetches
  Lloyd & Amos's code at `5181658dd674731029e7703241cfd22c3d3c936d`, builds
  it outside the repo, links our driver against their unmodified
  `board.cpp`, `sudokuant.cpp`, `sudokuantsystem.cpp`),
  `src/sudoku_ga/compiled.py`, `bench/prereg/{make_instances,run_prereg,
  analyze,validate_cpp}.py`, tests, and the instances
  `puzzles/generated/prereg.jsonl` (274 puzzles: P 200, E1 28, E2 6,
  E3 40). No existing solver file was changed.
* Licence check: their repository has no licence file and no licence or
  copyright statement in any file, so no file of theirs is in this repo.
* Build: Apple clang 21.0.0, `-O3`; their sources `-std=c++11`, ours
  `-std=c++17`. Binary sha256 is logged by the runner in
  `bench/results/prereg_machine.log`.
* Software: Python 3.12.16, numpy 2.5.5, PySAT 1.9.dev25 (CaDiCaL 1.9.5),
  macOS 26.6.2 on an Apple M3 Pro (5 performance + 6 efficiency cores).

## Validation gate (`bench/prereg/validate_cpp.py`, results in `bench/results/prereg_validation.json`)

Only existing instances were used.

1. **C++ DFS vs oracle**: 200 puzzles (easy50, top95, the 21 `instances/`
   files, and the 9x9/16x16 puzzles of `test.jsonl`): the C++ DFS
   (ascending order, no cutoff) solved all 200 with a valid grid and agreed
   with `oracle.solve_exact` on solvability on all 166 9x9 puzzles. The
   test suite also checks solution counts (`count` mode) against
   `solve_exact(count_limit=40)` on puzzles with several solutions and on an
   unsolvable one. **Pass.**
2. **Valid solutions**: 12 tuning puzzles x 3 seeds x {`acs`, `guided`,
   `interleaved`, `colony`}, 30 s: 62 of 144 runs solved (the 36x36 tuning
   puzzles are not solved by any mode), all 62 grids valid, no invalid
   claims. **Pass.**
3. **Equal-time rule**: in the 69 hybrid runs with >= 10 restarts, colony
   time / DFS time ranged 0.76-1.01 (median 0.98), all within 0.5-2. The
   Luby cutoff rule (restart i stops at the first multiple of 64 above
   Luby(i) x 200 nodes) is checked by `tests/test_compiled.py`. **Pass.**
4. **Our C++ colony vs their ACS** (25x25 tuning puzzles, 18 runs each):
   theirs solved 17/18, median 1.40 s; ours 13/18, median 1.37 s (median
   168 cycles). Their `Solve` does not expose a cycle count, so the protocol's
   "cycle counts of the same order" was checked as time-to-solve instead
   (noted as a deviation in the report). Same order of magnitude. **Pass.**

The gate passed, so all seven solvers of PROTOCOL.md section 2 run and H3
stays in the Holm family.

A dry run of the runner and the analysis used one old `test.jsonl`
puzzle per set (results kept in the scratch directory, not in the repo).
