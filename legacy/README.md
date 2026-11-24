# Legacy baseline

`sudoku_legacy.py` is this repository's original (Feb 2024) script. Its genetic
algorithm is **not original work**: it is adapted from
[ctjacobs/sudoku-genetic-algorithm](https://github.com/ctjacobs/sudoku-genetic-algorithm)
(Copyright (c) 2009, 2017 Christian Thomas Jacobs). That upstream repository has no
licence file, so this file is **excluded from the MIT licence** that covers the rest
of the repository. The 2024 contribution was the Tkinter grid and the live
Fitness-vs-Generation matplotlib plot (`legacy_gui.png`).

It is kept only as a benchmark baseline. `headless.py` runs it without a window by
substituting a stub for its viewer class (which also enforces the time cap and
counts generations, restarts and fitness evaluations); the GA code is untouched.

Run the original GUI (9x9 only):

```bash
uv run python legacy/sudoku_legacy.py instances/instance-1.txt
```
