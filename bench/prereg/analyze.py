"""Analysis of the pre-registered study, exactly as declared in PROTOCOL.md section 6.

Reads ``bench/results/prereg_runs.csv`` (and ``prereg_machine.log``), writes
``bench/results/prereg_summary.md``. If this script and the protocol
disagree, the protocol wins.

* Per-run TTS = seconds if solved, else +inf.
* Per-puzzle TTS of a stochastic solver = median of its runs
  (``np.quantile(..., 0.5, method="inverted_cdf")``); for ``sat`` its run.
* Paired comparison A vs B: per-puzzle wins/losses, ties dropped, two-sided
  exact binomial sign test; Holm across H1-H3.
* Effect sizes: median of log2(TTS_A / TTS_B) over puzzles where both are
  finite, with a 95% percentile bootstrap over puzzles (10,000 resamples);
  per solver success with a Wilson interval and the pooled median TTS with
  a puzzle-cluster bootstrap interval.

    uv run python bench/prereg/analyze.py [runs.csv]
"""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "bench" / "results"
B = 10_000
SEED = 20261125

PY_G, PY_A, PY_C = "h-prop-guided-restarts:u200", "aco", "h-prop-interleaved:u200"
CPP_G, CPP_A, CPP_C = "cpp-guided-restarts:u200", "cpp-acs", "cpp-interleaved:u200"
HYPOTHESES = [
    ("H1", "primary", PY_G, PY_A),
    ("H2", "secondary", PY_G, PY_C),
    ("H3", "secondary (compiled)", CPP_G, CPP_A),
]
ORDER = [PY_A, PY_G, PY_C, CPP_A, CPP_G, CPP_C, "sat"]
LABEL = {
    PY_A: "ACO (Python port)",
    PY_G: "guided-restarts (Python)",
    PY_C: "interleaved control (Python)",
    CPP_A: "ACS (Lloyd & Amos C++)",
    CPP_G: "guided-restarts (C++)",
    CPP_C: "interleaved control (C++)",
    "sat": "SAT (CaDiCaL)",
}


# ----------------------------------------------------------------- statistics
def sign_test(wins: int, losses: int) -> float:
    """Two-sided exact binomial test of wins vs losses with p0 = 0.5."""
    m = wins + losses
    if m == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(m, i) for i in range(k + 1)) / 2**m
    return min(1.0, 2 * tail)


def holm(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def wilcoxon(d: np.ndarray) -> tuple[float, int]:
    """Two-sided Wilcoxon signed-rank (normal approximation, tie and
    continuity corrections, zero differences dropped); returns (p, n)."""
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return 1.0, 0
    a = np.abs(d)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(n)
    sa = a[order]
    i = 0
    tie_term = 0.0
    while i < n:
        j = i
        while j + 1 < n and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        t = j - i + 1
        tie_term += t**3 - t
        i = j + 1
    wplus = ranks[d > 0].sum()
    mu = n * (n + 1) / 4
    var = n * (n + 1) * (2 * n + 1) / 24 - tie_term / 48
    if var <= 0:
        return 1.0, n
    z = (abs(wplus - mu) - 0.5) / math.sqrt(var)
    return math.erfc(z / math.sqrt(2)), n


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def med(x) -> float:
    return float(np.quantile(np.asarray(x, dtype=float), 0.5, method="inverted_cdf"))


def boot_ci(values: np.ndarray, stat, rng: np.random.Generator) -> tuple[float, float]:
    if len(values) == 0:
        return math.nan, math.nan
    idx = rng.integers(0, len(values), size=(B, len(values)))
    bs = np.array([stat(values[i]) for i in idx])
    lo, hi = np.quantile(bs, [0.025, 0.975], method="inverted_cdf")
    return float(lo), float(hi)


def cluster_median_ci(per_puzzle: list[np.ndarray], rng) -> tuple[float, float]:
    """Median TTS over all runs, resampling puzzles (clusters of runs)."""
    k = len(per_puzzle)
    if k == 0:
        return math.nan, math.nan
    bs = np.empty(B)
    for b in range(B):
        pick = rng.integers(0, k, size=k)
        bs[b] = med(np.concatenate([per_puzzle[i] for i in pick]))
    lo, hi = np.quantile(bs, [0.025, 0.975], method="inverted_cdf")
    return float(lo), float(hi)


# ------------------------------------------------------------------- data
def load(path: Path):
    rows = list(csv.DictReader(path.open()))
    bad = [r for r in rows if r["valid"] != r["solved"]]
    assert not bad, f"{len(bad)} rows with valid != solved"
    runs: dict[tuple[str, str], list[float]] = defaultdict(list)
    meta: dict[str, dict] = {}
    for r in rows:
        t = float(r["seconds"]) if r["solved"] == "1" else math.inf
        runs[(r["instance"], r["solver"])].append(t)
        meta[r["instance"]] = {
            "set": r["set"],
            "n": int(r["n"]),
            "p": float(r["p"]),
            "cap": float(r["time_limit_s"]),
        }
    return rows, runs, meta


def puzzle_tts(runs, instances, solver, recensor: float | None = None) -> np.ndarray:
    out = []
    for i in instances:
        ts = np.array(runs.get((i, solver), []), dtype=float)
        if len(ts) == 0:
            out.append(math.nan)
            continue
        if recensor is not None:
            ts = np.where(ts > recensor, math.inf, ts)
        out.append(med(ts))
    return np.array(out)


def compare(runs, instances, a, b, rng, recensor=None, cap=30.0) -> dict:
    ta = puzzle_tts(runs, instances, a, recensor)
    tb = puzzle_tts(runs, instances, b, recensor)
    ok = ~(np.isnan(ta) | np.isnan(tb))
    ta, tb = ta[ok], tb[ok]
    wins, losses = int((ta < tb).sum()), int((ta > tb).sum())
    ties = int((ta == tb).sum())
    fin = np.isfinite(ta) & np.isfinite(tb)
    lr = np.log2(ta[fin] / tb[fin])
    est = float(np.median(lr)) if len(lr) else math.nan
    lo, hi = boot_ci(lr, np.median, rng) if len(lr) else (math.nan, math.nan)
    sub = math.log10(2 * (recensor or cap))
    la = np.where(np.isfinite(ta), np.log10(np.maximum(ta, 1e-9)), sub)
    lb = np.where(np.isfinite(tb), np.log10(np.maximum(tb, 1e-9)), sub)
    wp, wn = wilcoxon(la - lb)
    return dict(
        wins=wins,
        losses=losses,
        ties=ties,
        p=sign_test(wins, losses),
        n_both=int(fin.sum()),
        log2=est,
        log2_lo=lo,
        log2_hi=hi,
        wilcoxon_p=wp,
        wilcoxon_n=wn,
        puzzles=int(ok.sum()),
    )


def ratio_txt(c: dict) -> str:
    """Speed of A relative to B: B's TTS / A's TTS (>1 = A faster)."""
    if math.isnan(c["log2"]):
        return "n/a"
    f = lambda x: 2 ** (-x)  # noqa: E731
    return f"{f(c['log2']):.2f}x [{f(c['log2_hi']):.2f}, {f(c['log2_lo']):.2f}]"


def fmt_t(x: float, cap: float) -> str:
    if math.isnan(x):
        return "n/a"
    if math.isinf(x):
        return f">{cap:g}"
    return f"{x:.3f}" if x < 1 else f"{x:.2f}"


# ------------------------------------------------------------------ report
def main(path: Path = RES / "prereg_runs.csv") -> None:
    rows, runs, meta = load(path)
    rng = np.random.default_rng(SEED)
    solvers = [s for s in ORDER if any(k[1] == s for k in runs)]
    by_set: dict[str, list[str]] = defaultdict(list)
    for i, m in sorted(meta.items(), key=lambda kv: (kv[1]["n"], kv[1]["p"], kv[0])):
        by_set[m["set"]].append(i)
    P = by_set.get("P", [])
    out = [
        "# Pre-registered study: results",
        "",
        f"Source: `{path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}`, "
        f"{len(rows)} runs on {len(meta)} puzzles. Protocol: "
        "[`bench/prereg/PROTOCOL.md`](../prereg/PROTOCOL.md). Generated by "
        "`bench/prereg/analyze.py`.",
        "",
    ]

    # Counts and integrity.
    out += [
        "## Runs",
        "",
        "| set | solver | puzzles | runs | solved | killed | invalid claims |",
        "|---|---|---|---|---|---|---|",
    ]
    for s in sorted(by_set):
        ids = set(by_set[s])
        for sv in solvers:
            rr = [r for r in rows if r["instance"] in ids and r["solver"] == sv]
            if not rr:
                continue
            out.append(
                f"| {s} | {LABEL[sv]} | {len({r['instance'] for r in rr})} | {len(rr)} | "
                f"{sum(r['solved'] == '1' for r in rr)} | "
                f"{sum(r.get('killed') == '1' for r in rr)} | "
                f"{sum(r.get('invalid_claim') == '1' for r in rr)} |"
            )
    out += [
        "",
        "Every claimed solution was re-checked with `grid.is_solution`; "
        "`solved` = 1 only if it passed (the script asserts `valid == solved`).",
        "",
    ]

    # Primary and secondary hypotheses.
    present = [h for h in HYPOTHESES if any((i, h[2]) in runs for i in P)]
    comps = {h[0]: compare(runs, P, h[2], h[3], rng) for h in present}
    adj = holm({k: c["p"] for k, c in comps.items()})
    out += [
        "## Pre-registered tests (set P: 25x25, p = 0.30-0.50, 30 s cap)",
        "",
        "Per-puzzle TTS = median of the puzzle's 5 runs (unsolved = +inf). A wins a "
        "puzzle if its per-puzzle TTS is lower; ties (in practice both > cap) dropped. "
        "Two-sided exact sign test, Holm-adjusted across the hypotheses listed. "
        "Speed ratio = B's TTS / A's TTS (> 1: A faster), median over puzzles both "
        "solved, 95% bootstrap CI over puzzles.",
        "",
        "| id | role | A | B | A wins | B wins | ties | sign-test p | Holm p | "
        "reject H0 at 0.05 | speed ratio A vs B [95% CI] (puzzles) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for hid, role, a, b in present:
        c = comps[hid]
        rej = adj[hid] < 0.05
        direction = ("A faster" if c["wins"] > c["losses"] else "B faster") if rej else "no"
        out.append(
            f"| {hid} | {role} | {LABEL[a]} | {LABEL[b]} | {c['wins']} | {c['losses']} | "
            f"{c['ties']} | {c['p']:.2g} | {adj[hid]:.2g} | {'yes, ' + direction if rej else 'no'}"
            f" | {ratio_txt(c)} ({c['n_both']}) |"
        )
    out.append("")

    # Per-solver success and pooled median on P.
    def solver_table(ids: list[str], title: str) -> list[str]:
        cap = meta[ids[0]]["cap"]
        t = [
            title,
            "",
            "| solver | solved / runs | 95% Wilson | median TTS [95% cluster "
            "bootstrap] | puzzles with per-puzzle TTS <= cap |",
            "|---|---|---|---|---|",
        ]
        for sv in solvers:
            per = [np.array(runs[(i, sv)]) for i in ids if (i, sv) in runs]
            if not per:
                continue
            allr = np.concatenate(per)
            k, n = int(np.isfinite(allr).sum()), len(allr)
            lo, hi = wilson(k, n)
            m = med(allr)
            clo, chi = cluster_median_ci(per, rng)
            pz = int(sum(np.isfinite(med(x)) for x in per))
            t.append(
                f"| {LABEL[sv]} | {k}/{n} | {lo:.3f}-{hi:.3f} | {fmt_t(m, cap)} "
                f"[{fmt_t(clo, cap)}, {fmt_t(chi, cap)}] | {pz}/{len(per)} |"
            )
        return t + [""]

    if P:
        out += solver_table(P, "### Success and time-to-solve per solver (set P)")

    # Supporting analyses.
    out += [
        "## Supporting analyses (declared; not part of the decision)",
        "",
        "### Wilcoxon signed-rank on log10 per-puzzle TTS (+inf -> log10(2 x cap))",
        "",
        "| id | puzzles (non-zero differences) | p (two-sided, normal approx.) |",
        "|---|---|---|",
    ]
    for hid, *_ in present:
        c = comps[hid]
        out.append(f"| {hid} | {c['wilcoxon_n']} | {c['wilcoxon_p']:.2g} |")
    out += [
        "",
        "### Per given fraction (uncorrected)",
        "",
        "| p | id | A wins | B wins | ties | sign-test p | speed ratio A vs B [95% CI] |",
        "|---|---|---|---|---|---|---|",
    ]
    for p in sorted({meta[i]["p"] for i in P}):
        ids = [i for i in P if meta[i]["p"] == p]
        for hid, _, a, b in present:
            c = compare(runs, ids, a, b, rng)
            out.append(
                f"| {p:.2f} | {hid} | {c['wins']} | {c['losses']} | {c['ties']} | "
                f"{c['p']:.2g} | {ratio_txt(c)} |"
            )
    out += [
        "",
        "### Re-censored at 10 s (every time > 10 s counts as unsolved)",
        "",
        "| id | A wins | B wins | ties | sign-test p | Holm p |",
        "|---|---|---|---|---|---|",
    ]
    rc = {h[0]: compare(runs, P, h[2], h[3], rng, recensor=10.0) for h in present}
    rca = holm({k: c["p"] for k, c in rc.items()})
    for hid, *_ in present:
        c = rc[hid]
        out.append(
            f"| {hid} | {c['wins']} | {c['losses']} | {c['ties']} | {c['p']:.2g} | {rca[hid]:.2g} |"
        )
    out += [
        "",
        "### Which component found the solution (solved hybrid runs, set P)",
        "",
        "| solver | DFS | colony |",
        "|---|---|---|",
    ]
    for sv in (PY_G, PY_C, CPP_G, CPP_C):
        rr = [r for r in rows if r["set"] == "P" and r["solver"] == sv and r["solved"] == "1"]
        if rr:
            d = sum(r["finisher"] == "dfs" for r in rr)
            out.append(f"| {LABEL[sv]} | {d}/{len(rr)} | {len(rr) - d}/{len(rr)} |")
    out.append("")

    # Descriptive comparisons.
    out += [
        "## Descriptive comparisons on set P (no tests)",
        "",
        "| A | B | A wins | B wins | ties | speed ratio A vs B [95% CI] (puzzles) |",
        "|---|---|---|---|---|---|",
    ]
    pairs = [("sat", s) for s in solvers if s != "sat"] + [
        (CPP_A, PY_A),
        (CPP_G, PY_G),
        (CPP_C, PY_C),
        (CPP_G, CPP_C),
        (PY_C, PY_A),
        (CPP_C, CPP_A),
    ]
    for a, b in pairs:
        if a in solvers and b in solvers and P:
            c = compare(runs, P, a, b, rng)
            out.append(
                f"| {LABEL[a]} | {LABEL[b]} | {c['wins']} | {c['losses']} | {c['ties']} | "
                f"{ratio_txt(c)} ({c['n_both']}) |"
            )
    out.append("")

    # Exploratory sets.
    out += [
        "## Exploratory sets (E1: 36x36, E2: 49x49, both 300 s cap; E3: 16x16 low p "
        "and 25x25 high p, 30 s cap)",
        "",
        "Uncorrected; no claims beyond these puzzles.",
        "",
    ]
    for s in ("E3", "E1", "E2"):
        ids_all = by_set.get(s, [])
        for n in sorted({meta[i]["n"] for i in ids_all}):
            ids_n = [i for i in ids_all if meta[i]["n"] == n]
            cap = meta[ids_n[0]]["cap"]
            ps = sorted({meta[i]["p"] for i in ids_n})
            out += [
                f"### {s}: {n}x{n}, cap {cap:g} s",
                "",
                "| solver | " + " | ".join(f"p={p:.2f}" for p in ps) + " |",
                "|---|" + "---|" * len(ps),
            ]
            for sv in solvers:
                cells = []
                for p in ps:
                    ids = [i for i in ids_n if meta[i]["p"] == p]
                    allr = [t for i in ids for t in runs.get((i, sv), [])]
                    if not allr:
                        cells.append("")
                        continue
                    k = sum(math.isfinite(t) for t in allr)
                    cells.append(f"{k}/{len(allr)} · {fmt_t(med(allr), cap)}")
                out.append(f"| {LABEL[sv]} | " + " | ".join(cells) + " |")
            out += [
                "",
                "Cells: solved/runs · median TTS (s).",
                "",
                "| A | B | A wins | B wins | ties | sign-test p (uncorrected) | speed ratio |",
                "|---|---|---|---|---|---|---|",
            ]
            for _, _, a, b in HYPOTHESES:
                if a in solvers and b in solvers:
                    c = compare(runs, ids_n, a, b, rng, cap=cap)
                    out.append(
                        f"| {LABEL[a]} | {LABEL[b]} | {c['wins']} | {c['losses']} | "
                        f"{c['ties']} | {c['p']:.2g} | {ratio_txt(c)} |"
                    )
            out.append("")

    # Machine and load.
    log = path.with_name("prereg_machine.log")
    if log.exists():
        recs = [json.loads(line) for line in log.open() if line.strip()]
        starts = [r["start"] for r in recs if "start" in r]
        loads = np.array([r["load"][0] for r in recs if "load" in r])
        out += ["## Machine and load", ""]
        if starts:
            s0 = starts[0]
            out.append(
                f"- {s0['cpu']}, {s0['ncpu']} logical CPUs (performance/efficiency "
                f"cores: {'/'.join(s0.get('perflevels', []))}), {s0['platform']}; "
                f"Python {s0['python']}, numpy {s0['numpy']}, PySAT {s0['pysat']}; "
                f"{s0['cxx']}; {s0['workers']} workers."
            )
            out.append(
                f"- Code: commit `{s0['git_head'][:10]}` (dirty: {s0['git_dirty']}); "
                f"binary sha256 `{s0['acs_bin_sha256'][:16]}...`; "
                f"{len(starts)} runner start(s)."
            )
        if len(loads):
            out.append(
                f"- 1-minute load average over {len(loads)} samples: median "
                f"{np.median(loads):.1f}, 90th percentile {np.quantile(loads, 0.9):.1f}, "
                f"max {loads.max():.1f}."
            )
        fins = [float(r["finished_at"]) for r in rows if r.get("finished_at")]
        if fins:
            out.append(
                f"- Wall clock from first to last finished run: "
                f"{(max(fins) - min(fins)) / 3600:.1f} h."
            )
        out.append("")

    path.with_name("prereg_summary.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else RES / "prereg_runs.csv")
