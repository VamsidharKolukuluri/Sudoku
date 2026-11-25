"""Tkinter viewer: live grid plus a Fitness-vs-Generation plot.

The GA runs in the Tk main thread. Its per-generation callback pumps Tk events
and redraws the grid at most ``FRAME_S`` apart and the matplotlib plot at most
``PLOT_S`` apart (a plot redraw costs ~17 ms), so the window stays responsive
while the GA keeps most of its headless speed. Stop (or closing the window)
ends the run and keeps the best grid found. Requires the optional
``matplotlib`` dependency (``pip install sudoku-ga[gui]``).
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
FRAME_S = 1 / 30  # min seconds between grid redraws / event pumps
PLOT_S = 0.25  # min seconds between matplotlib redraws


class SudokuViewer:
    def __init__(self, ga: MemeticSudokuGA):
        self.ga = ga
        self.n, self.b = ga.n, ga.b
        self.gens: list[int] = []
        self.fits: list[int] = []
        self.result: GAResult | None = None
        self.running = False
        self.stop_requested = False
        self.closed = False
        self._shown: dict[tuple[int, int], tuple[str, str]] = {}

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
        self.button = tk.Button(left, text="Solve", command=self._on_button, width=8)
        self.button.pack(anchor="w", pady=4)
        legend = (
            "grey = given, blue = forced by propagation, white = filled by the GA,\n"
            "red digit = in a column/box conflict.   Space = Solve / Stop"
        )
        tk.Label(left, text=legend, font=("Helvetica", 10), fg="#555", justify="left").pack(
            anchor="w"
        )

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

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.bind("<space>", lambda _e: self._on_button())
        self._show(ga.prop.grid)

    def _on_button(self) -> None:
        if self.running:
            self.stop_requested = True
        elif self.result is None:
            self.solve()

    def _on_close(self) -> None:
        if self.running:  # let the GA loop unwind first; solve() destroys the window
            self.stop_requested = self.closed = True
        else:
            self.root.destroy()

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
                state = (str(v) if v else "", BAD_FG if bad[r, c] else OK_FG)
                if self._shown.get((r, c)) == state:
                    continue  # Tk config calls dominate redraw cost; skip unchanged cells
                self._shown[(r, c)] = state
                bg = GIVEN_BG if given[r, c] else FORCED_BG if forced[r, c] else OPEN_BG
                self.cells[r][c].config(text=state[0], bg=bg, fg=state[1])

    def _plot(self) -> None:
        self.line.set_data(self.gens, self.fits)
        self.ax.relim()
        self.ax.autoscale_view()
        self.canvas.draw_idle()

    # --------------------------------------------------------------- run
    def _callback(self, gen: int, best: int, grid: np.ndarray) -> bool:
        self.gens.append(gen)
        self.fits.append(best)
        now = time.perf_counter()
        if now - self._last_frame >= FRAME_S:
            self._last_frame = now
            self._show(grid)
            if now - self._last_plot >= PLOT_S:
                self._last_plot = now
                self._plot()
            self.status.set(f"Generation {gen}   best fitness {best}   time {now - self.t0:.1f}s")
            self.root.update()
        return self.stop_requested

    def solve(self) -> None:
        if self.result is not None or self.running:
            return
        self.t0 = time.perf_counter()
        self._last_frame = self._last_plot = 0.0
        self.running = True
        self.button.config(text="Stop")
        try:
            self.result = self.ga.run(callback=self._callback)
        finally:
            self.running = False
        if self.closed:
            self.root.destroy()
            return
        self.button.config(text="Solve", state="disabled")
        r = self.result
        self._show(r.grid)
        self._plot()
        how = "by propagation alone" if r.solved_by_propagation else f"in {r.generations} gens"
        verdict = f"Solved {how}" if r.solved else f"Not solved (best fitness {r.best_fitness})"
        if r.stopped:
            verdict = f"Stopped after {r.generations} gens (best fitness {r.best_fitness})"
        self.status.set(
            verdict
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
    if result is None:  # window closed before solving: don't start a hidden full run
        result = ga.run(callback=lambda *_: True)
    return result
