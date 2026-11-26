# Legacy baseline

`sudoku_legacy.py` is this repository's original (Feb 2024) script. Its genetic
algorithm is **not original work**: it is adapted from
[ctjacobs/sudoku-genetic-algorithm](https://github.com/ctjacobs/sudoku-genetic-algorithm)
(Copyright (c) 2009, 2017 Christian Thomas Jacobs). That upstream repository has no
licence, so **its code is not stored in this repository**. The 2024 contribution was
the Tkinter grid and the live Fitness-vs-Generation matplotlib plot
(`legacy_gui.png`).

`build_legacy.py` rebuilds the file locally: it downloads the upstream `sudoku.py`
at commit `47e9672`, checks its sha256, and assembles the 2024 script from
`sudoku_legacy.recipe.json`. The recipe holds line ranges of the upstream file plus
the text written in 2024: the viewer, the header, and the edits to five GA methods.
The output is checked against the sha256 of the original 2024 file, so the baseline
is byte-for-byte the code that was benchmarked. The built file and the download
cache (`_upstream/`) are git-ignored.

The viewer and header are covered by the repository's MIT licence. The recipe lines
that are edits of upstream methods are not, and remain the upstream author's.

It is kept only as a benchmark baseline. `headless.py` builds it on first use
(network access needed once) and runs it without a window by substituting a stub
for its viewer class (which also enforces the time cap and counts generations,
restarts and fitness evaluations); the GA code is untouched.

Run the original GUI (9x9 only):

```bash
uv run python legacy/build_legacy.py
uv run python legacy/sudoku_legacy.py instances/instance-1.txt
```
