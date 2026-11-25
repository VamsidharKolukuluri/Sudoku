"""Summarise the large-puzzle benchmark: success rates, time-to-solve, plots.

Reads ``bench/results/large_test.csv`` and writes
``bench/results/large_summary.md`` and ``bench/results/large_success.png``.

Statistics, per (size, given fraction, solver), pooled over instances and
seeds:

* success = solved runs / runs, with a 95% Wilson interval;
* time-to-solve (TTS) per run = seconds if solved, +inf otherwise
  (censored at the cap); median and p90 of TTS with a 95% bootstrap
  interval (2000 resamples of runs). A statistic that is +inf is shown as
  "> cap".

    uv run python bench/large/report_large.py
"""

from __future__ import annotations

import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "bench" / "results"

LABELS = {
    "dfs-mrv": "Exact baseline: DFS + MRV",
    "memetic": "Memetic GA",
    "aco": "ACO + propagation (Lloyd & Amos)",
    "sa": "SA (Lewis)",
    "abc": "ABC",
    "dfs-prop": "ref: DFS + MRV + singles",
    "dlx": "ref: Algorithm X (DLX)",
    "sat": "ref: SAT (CaDiCaL)",
}


def label(s: str) -> str:
    if s in LABELS:
        return LABELS[s]
    if s.startswith("h-"):
        return "hybrid " + s[2:]
    return s


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def quant_ci(tts: np.ndarray, q: float, rng: np.random.Generator) -> tuple[float, float, float]:
    est = float(np.quantile(tts, q, method="inverted_cdf"))
    boots = [
        float(np.quantile(rng.choice(tts, len(tts)), q, method="inverted_cdf")) for _ in range(2000)
    ]
    lo, hi = np.quantile(boots, [0.025, 0.975], method="inverted_cdf")
    return est, float(lo), float(hi)


def fmt_t(x: float, cap: float) -> str:
    if math.isinf(x):
        return f">{cap:g}"
    return f"{x:.3f}" if x < 1 else f"{x:.1f}"


def fmt_ci(est, lo, hi, cap) -> str:
    return f"{fmt_t(est, cap)} [{fmt_t(lo, cap)}, {fmt_t(hi, cap)}]"


def main(path: Path = RES / "large_test.csv") -> None:
    rows = list(csv.DictReader(path.open()))
    bad = [r for r in rows if r["valid"] != r["solved"]]
    assert not bad, f"{len(bad)} runs claim success without a valid grid"
    groups: dict[tuple[int, float, str], list[dict]] = defaultdict(list)
    for r in rows:
        groups[(int(r["n"]), float(r["p"]), r["solver"])].append(r)
    solvers = sorted({r["solver"] for r in rows}, key=lambda s: (list(LABELS).index(s)
                     if s in LABELS else 100, s))  # fmt: skip
    cap = max(float(r["time_limit_s"]) for r in rows)
    rng = np.random.default_rng(0)
    stats = {}
    for key, rs in groups.items():
        tts = np.array([float(r["seconds"]) if r["solved"] == "1" else np.inf for r in rs])
        k = int(sum(r["solved"] == "1" for r in rs))
        stats[key] = {
            "k": k,
            "n": len(rs),
            "wilson": wilson(k, len(rs)),
            "median": quant_ci(tts, 0.5, rng),
            "p90": quant_ci(tts, 0.9, rng),
            "instances": len({r["instance"] for r in rs}),
        }
    sizes = sorted({k[0] for k in groups})
    out = [
        "# Large-puzzle benchmark (generated Lewis-style instances)",
        "",
        f"Source: `{path.relative_to(ROOT)}` ({len(rows)} runs). Cap {cap:g} s per run. "
        "Success = solved/runs with a 95% Wilson interval; TTS = time to solve "
        "(unsolved runs count as +inf), median and p90 with 95% bootstrap intervals. "
        "Deterministic solvers (DFS+MRV, DLX, DFS+singles, SAT) run once per instance, "
        "ACO, SA and the hybrids with seeds 0, 1, 2, the memetic GA and ABC with seeds 0, 1.",
        "",
    ]
    for n in sizes:
        ps = sorted({k[1] for k in groups if k[0] == n})
        out += [f"## {n}x{n}", ""]
        out.append("| solver | " + " | ".join(f"p={p:.2f}" for p in ps) + " |")
        out.append("|---|" + "---|" * len(ps))
        for s in solvers:
            cells = []
            for p in ps:
                st = stats.get((n, p, s))
                if st is None:
                    cells.append("")
                    continue
                cells.append(f"{st['k']}/{st['n']} · {fmt_t(st['median'][0], cap)} s")
            if any(cells):
                out.append(f"| {label(s)} | " + " | ".join(cells) + " |")
        out += ["", "Cells: solved/runs · median TTS.", ""]
    # Detailed table with intervals.
    out += [
        "## All groups with intervals",
        "",
        "| n | p | solver | solved | 95% CI | median TTS [95% CI] | p90 TTS [95% CI] |",
        "|---|---|---|---|---|---|---|",
    ]
    order = sorted(stats, key=lambda k: (k[0], k[1], solvers.index(k[2])))
    for n, p, s in order:
        st = stats[(n, p, s)]
        lo, hi = st["wilson"]
        out.append(
            f"| {n} | {p:.2f} | {label(s)} | {st['k']}/{st['n']} | {lo:.2f}-{hi:.2f} | "
            f"{fmt_ci(*st['median'], cap)} | {fmt_ci(*st['p90'], cap)} |"
        )
    (RES / "large_summary.md").write_text("\n".join(out) + "\n")
    print("\n".join(out[: 12 + 12 * len(sizes)]))
    _plot(stats, sizes, solvers)


def _plot(stats, sizes, solvers) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    show = [s for s in ["dfs-mrv", "aco", "sa", "memetic", "abc", "h-guided-restarts",
                        "h-portfolio-shared", "dlx", "sat"] if s in solvers]  # fmt: skip
    style = {"dfs-mrv": ("k", "-", 2.5), "dlx": ("0.5", ":", 1.5), "sat": ("0.5", "--", 1.5)}
    fig, axes = plt.subplots(1, len(sizes), figsize=(3.2 * len(sizes), 3.2), sharey=True)
    for ax, n in zip(np.atleast_1d(axes), sizes, strict=True):
        for s in show:
            ps = sorted(p for (nn, p, ss) in stats if nn == n and ss == s)
            if not ps:
                continue
            ys = [stats[(n, p, s)]["k"] / stats[(n, p, s)]["n"] for p in ps]
            c, ls, lw = style.get(s, (None, "-", 1.2))
            ax.plot(ps, ys, color=c, ls=ls, lw=lw, marker="o", ms=3, label=label(s))
        ax.set_title(f"{n}x{n}")
        ax.set_xlabel("given fraction p")
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("runs solved within cap")
    handles, labels = np.atleast_1d(axes)[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(RES / "large_success.png", dpi=130)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else RES / "large_test.csv")
