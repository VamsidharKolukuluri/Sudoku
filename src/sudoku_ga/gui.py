"""Tkinter viewer: live grid plus a Fitness-vs-Generation plot.

The GA runs in the Tk main thread; its per-generation callback refreshes the
widgets every few generations, so the window stays responsive without
threads. Requires the optional ``matplotlib`` dependency (``pip install
sudoku-ga[gui]``).
"""

from __future__ import annotations

import time
import tkinter as tk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from .ga import GAResult, MemeticSudokuGA

GIVEN_BG, FORCED_BG, OPEN_BG = "#e6e6e6", "#dbeafe", "#ffffff"
OK_FG, BAD_FG = "#111111", "#c62828"


class _WindowClosed(Exception):
    pass


class SudokuViewer:
    def __init__(self, ga: MemeticSudokuGA, refresh_every: int = 5):
        self.ga = ga
        self.n, self.b = ga.n, ga.b
        self.refresh_every = refresh_every
        self.gens: list[int] = []
        self.fits: list[int] = []
        self.result: GAResult | None = None

        self.root = tk.Tk()
        self.root.title("Sudoku - memetic GA")
        left = tk.Frame(self.root, padx=10, pady=10)
        left.grid(row=0, column=0, sticky="n")
        right = tk.Frame(self.root, padx=10, pady=10)
        right.grid(row=0, column=1, sticky="n")

        font = ("Helvetica", 18 if self.n == 9 else 11)
        self.cells = []
        board = tk.Frame(left, bg="black", bd=2)
        board.pack()
        for r in range(self.n):
            row = []
            for c in range(self.n):
                pad = (2 if c % self.b == 0 and c else 0, 2 if r % self.b == 0 and r else 0)
                lbl = tk.Label(board, width=2, font=font, relief="flat", bd=0)
                lbl.grid(row=r, column=c, padx=(pad[0], 1), pady=(pad[1], 1), ipadx=4, ipady=2)
                row.append(lbl)
            self.cells.append(row)

        self.status = tk.StringVar(value="Press Solve")
        tk.Label(left, textvariable=self.status, justify="left", font=("Helvetica", 12)).pack(
            anchor="w", pady=(8, 0)
        )
        tk.Button(left, text="Solve", command=self.solve).pack(anchor="w", pady=4)
        legend = "grey = given, blue = forced by propagation, red = cell in a conflict"
        tk.Label(left, text=legend, font=("Helvetica", 10), fg="#555").pack(anchor="w")

        self.fig = Figure(figsize=(5.2, 3.6), dpi=100)
        self.ax = self.fig.add_subplot(111)
        (self.line,) = self.ax.plot([], [], color="#1f77b4", lw=1.5)
        self.ax.set_xlabel("Generation")
        self.ax.set_ylabel("Best fitness (conflicts, 0 = solved)")
        self.ax.set_title("Fitness vs. generation")
        self.ax.grid(alpha=0.3)
        self.fig.tight_layout()
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack()

        self._show(ga.prop.grid)

    # ----------------------------------------------------------- drawing
    def _conflict_mask(self, grid: np.ndarray) -> np.ndarray:
        n, b = self.n, self.b
        mask = np.zeros((n, n), dtype=bool)
        for c in range(n):
            col = grid[:, c]
            vals, counts = np.unique(col[col > 0], return_counts=True)
            mask[:, c] |= np.isin(col, vals[counts > 1])
        for br in range(0, n, b):
            for bc in range(0, n, b):
                box = grid[br : br + b, bc : bc + b]
                vals, counts = np.unique(box[box > 0], return_counts=True)
                mask[br : br + b, bc : bc + b] |= np.isin(box, vals[counts > 1])
        return mask

    def _show(self, grid: np.ndarray) -> None:
        given = self.ga.puzzle > 0
        forced = (self.ga.prop.grid > 0) & ~given
        bad = self._conflict_mask(grid)
        for r in range(self.n):
            for c in range(self.n):
                v = int(grid[r, c])
                bg = GIVEN_BG if given[r, c] else FORCED_BG if forced[r, c] else OPEN_BG
                self.cells[r][c].config(
                    text=str(v) if v else "", bg=bg, fg=BAD_FG if bad[r, c] else OK_FG
                )

    def _plot(self) -> None:
        self.line.set_data(self.gens, self.fits)
        self.ax.relim()
        self.ax.autoscale_view()
        self.canvas.draw_idle()

    # --------------------------------------------------------------- run
    def _callback(self, gen: int, best: int, grid: np.ndarray) -> None:
        self.gens.append(gen)
        self.fits.append(best)
        if gen % self.refresh_every == 0 or best == 0:
            self._show(grid)
            self._plot()
            self.status.set(
                f"Generation {gen}   best fitness {best}   "
                f"time {time.perf_counter() - self.t0:.1f}s"
            )
            try:
                self.root.update()
            except tk.TclError as exc:  # window closed mid-run
                raise _WindowClosed from exc

    def solve(self) -> None:
        if self.result is not None:
            return
        self.t0 = time.perf_counter()
        try:
            self.result = self.ga.run(callback=self._callback)
        except _WindowClosed:
            return
        r = self.result
        self._show(r.grid)
        self._plot()
        how = "by propagation alone" if r.solved_by_propagation else f"in {r.generations} gens"
        self.status.set(
            (f"Solved {how}" if r.solved else f"Not solved (best fitness {r.best_fitness})")
            + f"\n{r.seconds:.2f}s, {r.fitness_evals} fitness evals, {r.restarts} restarts, "
            f"{r.forced_cells} cells forced by propagation"
        )

    def mainloop(self) -> GAResult | None:
        self.root.mainloop()
        return self.result


def run_gui(ga: MemeticSudokuGA, autostart: bool = True) -> GAResult:
    viewer = SudokuViewer(ga)
    if autostart:
        viewer.root.after(300, viewer.solve)
    result = viewer.mainloop()
    if result is None:  # window closed before solving
        result = ga.run()
    return result
