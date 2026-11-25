# Puzzle sets

| File | Puzzles | Source |
|---|---|---|
| `easy50.txt` | 50 | Peter Norvig, "Solving Every Sudoku Puzzle" (norvig.com/sudoku.html), originally from Project Euler problem 96 |
| `top95.txt` | 95 | Peter Norvig, same essay; a collection of hard puzzles circulated on Sudoku forums |
| `hardest.txt` | 11 | Peter Norvig, same essay; puzzles that were labelled "hardest" in various sources (not used in the benchmark) |

Files were copied verbatim from [norvig/pytudes](https://github.com/norvig/pytudes)
(`py/sudoku-easy50.txt`, `py/sudoku-top95.txt`, `py/sudoku-hardest.txt`) at commit
`4ded8c819fa62bd0bed3cc4211b096a905d53bc9`. The pytudes repository is MIT-licensed,
Copyright (c) 2010-2017 Peter Norvig. Format: one puzzle per line, 81 characters,
`0` or `.` for a blank.

The `instances/` directory at the repository root holds the 15 puzzles that came
with the original project (9 of them 9x9, the rest 16x16 and 25x25).

## Generated instances (`generated/`)

`generated/test.jsonl` (102 puzzles) and `generated/tuning.jsonl` (12 puzzles) were
made by this repository (`bench/large/make_instances.py`, MIT like the code) in the
style of Lewis (2007): a random full grid (randomised exact search with
propagation and restarts, `sudoku_ga/instances.py`), then every cell kept with
probability `p`. Sizes 9x9 to 49x49, `p` from 0.30 to 0.60, fixed seeds (stored
per puzzle). Puzzles can have several solutions; any valid completion counts.
One JSON object per line: `id`, `n`, `p`, `seed`, `givens`, `cells` (row-major,
`0` = blank). The tuning file uses disjoint seeds and is used only to choose the
hybrids' hyper-parameters.
