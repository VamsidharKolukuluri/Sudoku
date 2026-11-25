"""Local browser demo: ``sudoku-ga web`` serves a page that drives the real solver.

Standard library only (``http.server``). Each solve runs in a worker thread;
its per-generation callback stores the latest state (coalesced, never queued)
and checks a stop flag, so Stop takes effect within one generation. Progress
is streamed to the page as Server-Sent Events at most ``STREAM_HZ`` times a
second. One running solve per client (browser tab); at most ``MAX_ACTIVE`` in
total.

Endpoints::

    GET  /                       the page (plus /static/app.js, /static/style.css)
    GET  /api/puzzles            bundled puzzle sets
    GET  /api/solvers            solver choices
    POST /api/parse   {text}     -> {n, cells} or 400
    POST /api/solve   {client, cells, solver, seed, time_limit} -> {job} (409 if busy)
    POST /api/stop    {job}
    GET  /api/stream?job=ID      text/event-stream: start, progress..., done
"""

from __future__ import annotations

import json
import math
import socket
import threading
import time
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from .ga import GAConfig, MemeticSudokuGA
from .grid import givens_consistent, is_solution, load_puzzles, parse_instance, parse_line
from .oracle import solve_exact
from .registry import META
from .registry import build as build_solver

STREAM_HZ = 30  # max progress events per second per stream
MAX_ACTIVE = 4  # concurrent solves across all clients
MAX_TIME_LIMIT = 120.0
ORACLE_CAP = 10.0  # seconds for the "exact solver" comparison run
STATIC = Path(__file__).with_name("webstatic")
ROOT = Path(__file__).resolve().parents[2]  # repo checkout: instances/, puzzles/

SOLVERS = {
    "memetic": ("Memetic GA (propagation + local search)", {}),
    "no-ls": ("GA without local search", {"local_search": False}),
    "no-prop": ("GA without propagation", {"propagation": False}),
    "plain": (
        "Plain GA (no propagation, no local search)",
        {"propagation": False, "local_search": False},
    ),
    **{k: (v[0], None) for k, v in META.items()},  # ACO, SA, ABC, hybrids
    "oracle": ("Exact baseline (backtracking DFS + MRV)", None),
}


# --------------------------------------------------------------------- puzzles
def _puzzle_sets() -> list[dict]:
    sets = []
    inst = sorted((ROOT / "instances").glob("instance-*.txt"), key=lambda p: int(p.stem[9:]))
    if inst:
        items = []
        for p in inst:
            g = load_puzzles(p)[0]
            items.append({"label": f"{p.stem} ({g.shape[0]}x{g.shape[0]})", "cells": _flat(g)})
        sets.append({"id": "repo", "name": "Repo instances (9x9, 16x16, 25x25)", "puzzles": items})
    for fname, name in [
        ("easy50", "Norvig easy50"),
        ("top95", "Norvig top95 (hard)"),
        ("hardest", "Norvig hardest"),
    ]:
        f = ROOT / "puzzles" / f"{fname}.txt"
        if f.exists():
            items = [
                {"label": f"{fname} #{i}", "cells": _flat(g)} for i, g in enumerate(load_puzzles(f))
            ]
            sets.append({"id": fname, "name": name, "puzzles": items})
    gen = ROOT / "puzzles" / "generated" / "test.jsonl"
    if gen.exists():
        items = []
        for line in gen.read_text().splitlines():
            d = json.loads(line)
            if d["n"] >= 16:
                label = f"{d['n']}x{d['n']}, {d['p']:.0%} givens, #{d['id'].rsplit('-', 1)[1]}"
                items.append({"label": label, "cells": d["cells"]})
        sets.append(
            {"id": "large", "name": "Generated large (Lewis-style, 16x16-49x49)", "puzzles": items}
        )
    return sets


def _flat(grid: np.ndarray) -> list[int]:
    return [int(v) for v in np.asarray(grid).ravel()]


def parse_text(text: str) -> np.ndarray:
    """An 81-char puzzle (``.``/``0`` blank) or the repo instance format."""
    text = text.strip()
    if not text:
        raise ValueError("empty puzzle")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) > 2 and len(lines[0].split()) == 1 and len(lines[1].split()) == 1:
        return parse_instance(text)
    if len(lines) > 1 and len(lines[0].split()) > 9:  # whitespace grid, -1/0 blank
        grid = np.array([[int(t) for t in ln.split()] for ln in lines], dtype=np.int8)
        grid[grid < 0] = 0
        return grid
    return parse_line(text)


def check_puzzle(cells: list) -> np.ndarray:
    n = math.isqrt(len(cells))
    b = math.isqrt(n)
    if n * n != len(cells) or b * b != n or b < 2 or b > 7:
        raise ValueError("puzzle must be 4x4, 9x9, 16x16, 25x25, 36x36 or 49x49")
    try:
        grid = np.array([int(v) for v in cells], dtype=np.int16).reshape(n, n)
    except (TypeError, ValueError) as exc:
        raise ValueError("cells must be integers") from exc
    if grid.min() < 0 or grid.max() > n:
        raise ValueError(f"cell values must be 0..{n}")
    grid = grid.astype(np.int8)
    if not givens_consistent(grid):
        raise ValueError("the givens repeat a digit in a row, column or box")
    return grid


# ------------------------------------------------------------------------ jobs
class _Busy(Exception):
    pass


@dataclass
class Job:
    id: str
    client: str
    solver: str
    puzzle: np.ndarray
    seed: int
    time_limit: float
    cond: threading.Condition = field(default_factory=threading.Condition)
    stop: threading.Event = field(default_factory=threading.Event)
    meta: dict | None = None
    state: dict | None = None
    version: int = 0
    history: list[int] = field(default_factory=list)
    done: dict | None = None
    subscribers: int = 0
    finished_at: float | None = None

    # Called from the worker thread.
    def publish(self, **state) -> None:
        state["t"] = time.time() * 1000  # wall clock ms, for solver-state -> pixels latency
        with self.cond:
            self.state = state
            self.version += 1
            self.cond.notify_all()

    def set_meta(self, meta: dict) -> None:
        with self.cond:
            self.meta = meta
            self.cond.notify_all()

    def finish(self, done: dict) -> None:
        with self.cond:
            self.done = done
            self.finished_at = time.monotonic()
            self.cond.notify_all()


class JobManager:
    def __init__(self, max_active: int = MAX_ACTIVE):
        self.max_active = max_active
        self.jobs: dict[str, Job] = {}
        self.lock = threading.Lock()

    def active(self) -> list[Job]:
        return [j for j in self.jobs.values() if j.done is None]

    def start(self, client: str, puzzle: np.ndarray, solver: str, seed: int, limit: float) -> Job:
        with self.lock:
            self._prune()
            mine = [j for j in self.active() if j.client == client]
            if mine:
                raise _Busy(f"a solve is already running for this page (job {mine[0].id})")
            if len(self.active()) >= self.max_active:
                raise _Busy("server busy: too many solves running, try again shortly")
            job = Job(uuid.uuid4().hex[:12], client, solver, puzzle, seed, limit)
            self.jobs[job.id] = job
        threading.Thread(target=_run_job, args=(job,), daemon=True, name=f"solve-{job.id}").start()
        return job

    def _prune(self) -> None:
        now = time.monotonic()
        for k in [k for k, j in self.jobs.items() if j.finished_at and now - j.finished_at > 600]:
            del self.jobs[k]


def _run_job(job: Job) -> None:
    try:
        if job.solver == "oracle":
            done = _run_oracle(job)
        elif job.solver in META:
            done = _run_meta(job)
        else:
            done = _run_ga(job)
    except Exception as exc:  # surface solver errors to the page instead of hanging it
        done = {"error": f"{type(exc).__name__}: {exc}", "solved": False}
    job.finish(done)


def _run_ga(job: Job) -> dict:
    cfg = GAConfig(max_generations=10**9, time_limit=job.time_limit, **SOLVERS[job.solver][1])
    t0 = time.perf_counter()
    ga = MemeticSudokuGA(job.puzzle, cfg, seed=job.seed)
    job.set_meta(
        {
            "solver": job.solver,
            "n": ga.n,
            "fixed": _flat(ga.prop.grid),
            "cost_label": "Conflicts",
            "iter_label": "Generation",
            "label": SOLVERS[job.solver][0],
        }
    )
    last = 0.0
    hist = job.history

    def callback(gen: int, best: int, grid: np.ndarray) -> bool:
        nonlocal last
        hist.append(best)  # list.append is atomic under the GIL; readers slice
        now = time.perf_counter()
        if now - last >= 0.005 or best == 0:  # copying the grid more often is pointless
            last = now
            job.publish(
                generation=gen,
                best=best,
                evals=ga.fitness_evals,
                elapsed=now - t0,
                grid=_flat(grid),
            )
        return job.stop.is_set()

    res = ga.run(callback)
    seconds = time.perf_counter() - t0
    _publish_reference_phase(job, res.solved, int(res.best_fitness), seconds, res.grid)
    oracle = _oracle_reference(job)
    return {
        "solved": bool(res.solved),
        "valid": bool(is_solution(res.grid, job.puzzle)),
        "stopped": bool(res.stopped),
        "best": int(res.best_fitness),
        "generations": int(res.generations),
        "evals": int(res.fitness_evals),
        "restarts": int(res.restarts),
        "forced": int(res.forced_cells),
        "by_propagation": bool(res.solved_by_propagation),
        "seconds": seconds,
        "grid": _flat(res.grid),
        "oracle": oracle,
    }


def _run_meta(job: Job) -> dict:
    """ACO, SA, ABC and the hybrids: same streaming contract as the GA."""
    t0 = time.perf_counter()
    solver = build_solver(job.solver, job.puzzle, job.seed, job.time_limit)
    label, cost_label, iter_label, _ = META[job.solver]
    fixed = getattr(solver, "base", None)  # ACO: grid after the initial propagation
    if fixed is not None:
        fixed_grid = _flat(fixed.grid())
    elif getattr(solver, "start", None) is not None:  # SA / ABC: propagated start grid
        fixed_grid = [int(v) for v in solver.start]
    else:
        fixed_grid = _flat(job.puzzle)
    job.set_meta(
        {
            "solver": job.solver,
            "n": int(job.puzzle.shape[0]),
            "fixed": fixed_grid,
            "cost_label": cost_label,
            "iter_label": iter_label,
            "label": label,
        }
    )
    last = 0.0
    hist = job.history
    it_now = [0]

    def evals() -> int:
        return int(getattr(solver, "steps", 0) or getattr(solver, "moves", 0)
                   or getattr(solver, "evals", 0) or getattr(solver, "nodes", 0))  # fmt: skip

    def callback(it: int, best: int, grid: np.ndarray) -> bool:
        nonlocal last
        it_now[0] = it
        hist.append(int(best))
        now = time.perf_counter()
        if now - last >= 0.005 or best == 0:
            last = now
            job.publish(
                generation=it, best=int(best), evals=evals(), elapsed=now - t0, grid=_flat(grid)
            )
        return job.stop.is_set()

    if hasattr(solver, "peek"):  # ACO: show the first ant mid-cycle on big grids

        def peek(ant) -> None:
            nonlocal last
            now = time.perf_counter()
            if now - last >= 0.02:
                last = now
                g = ant.grid()
                job.publish(
                    generation=it_now[0] + 1,
                    best=int((g == 0).sum()),
                    evals=evals(),
                    elapsed=now - t0,
                    grid=_flat(g),
                )

        solver.peek = peek
    res = solver.run(callback, stop=job.stop)
    seconds = time.perf_counter() - t0
    _publish_reference_phase(job, res.solved, int(res.best_cost), seconds, res.grid)
    oracle = _oracle_reference(job)
    return {
        "solved": bool(res.solved),
        "valid": bool(is_solution(res.grid, job.puzzle)),
        "stopped": bool(res.stopped),
        "best": int(res.best_cost),
        "generations": int(res.iterations),
        "evals": evals(),
        "restarts": int(res.restarts),
        "forced": int(res.forced_cells),
        "by_propagation": bool(res.solved and res.iterations == 0 and not res.nodes),
        "seconds": seconds,
        "grid": _flat(res.grid),
        "oracle": oracle,
        "finisher": getattr(solver, "finisher", ""),
    }


def _publish_reference_phase(job: Job, solved: bool, best: int, seconds: float, grid) -> None:
    """Show the final grid at once while the exact baseline is being timed."""
    if job.stop.is_set():
        return
    job.publish(
        generation=None,
        phase="reference",
        solved=bool(solved),
        best=best,
        elapsed=seconds,
        grid=_flat(grid),
    )


def _oracle_reference(job: Job) -> dict:
    """Time the exact solver on the same puzzle (capped) for the side-by-side."""
    t0 = time.perf_counter()
    sols, nodes = solve_exact(
        job.puzzle,
        progress=lambda *_: job.stop.is_set() or time.perf_counter() - t0 > ORACLE_CAP,
    )
    return {"solved": bool(sols), "seconds": time.perf_counter() - t0, "nodes": nodes}


def _run_oracle(job: Job) -> dict:
    n = job.puzzle.shape[0]
    job.set_meta(
        {"solver": "oracle", "n": n, "fixed": _flat(job.puzzle), "label": SOLVERS["oracle"][0]}
    )
    t0 = time.perf_counter()
    last = 0.0

    def progress(nodes: int, flat: list[int]) -> bool:
        nonlocal last
        now = time.perf_counter()
        if now - last >= 0.005:
            last = now
            job.publish(generation=None, nodes=nodes, elapsed=now - t0, grid=list(flat))
        return job.stop.is_set() or now - t0 > job.time_limit

    sols, nodes = solve_exact(job.puzzle, progress=progress, every=64)
    seconds = time.perf_counter() - t0
    grid = sols[0] if sols else job.puzzle
    return {
        "solved": bool(sols),
        "valid": bool(sols) and bool(is_solution(grid, job.puzzle)),
        "stopped": job.stop.is_set() and not sols,
        "nodes": nodes,
        "seconds": seconds,
        "grid": _flat(grid),
        "oracle": {"solved": bool(sols), "seconds": seconds, "nodes": nodes},
    }


# ---------------------------------------------------------------------- server
_STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/static/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/static/style.css": ("style.css", "text/css; charset=utf-8"),
}


class Handler(BaseHTTPRequestHandler):
    server_version = "sudoku-ga-web"
    manager: JobManager  # set on the server class by make_server
    puzzle_json: bytes

    def setup(self) -> None:
        super().setup()
        # Small SSE writes must not wait for Nagle's algorithm.
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def log_message(self, fmt: str, *args) -> None:  # quiet; errors still go to stderr
        pass

    # ------------------------------------------------------------- helpers
    def _send(self, status: int, body: bytes, ctype: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, obj) -> None:
        self._send(status, json.dumps(obj).encode(), "application/json")

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length > 1_000_000:
            raise ValueError("request too large")
        data = json.loads(self.rfile.read(length) or b"{}")
        if not isinstance(data, dict):
            raise ValueError("expected a JSON object")
        return data

    # -------------------------------------------------------------- routes
    def do_GET(self) -> None:
        url = urlparse(self.path)
        if url.path in _STATIC_FILES:
            name, ctype = _STATIC_FILES[url.path]
            self._send(200, (STATIC / name).read_bytes(), ctype)
        elif url.path == "/api/puzzles":
            self._send(200, self.server.puzzle_json, "application/json")
        elif url.path == "/api/solvers":
            self._json(200, [{"id": k, "name": v[0]} for k, v in SOLVERS.items()])
        elif url.path == "/api/stream":
            job = self.server.manager.jobs.get(parse_qs(url.query).get("job", [""])[0])
            if job is None:
                self._json(404, {"error": "unknown job"})
            else:
                self._stream(job)
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            body = self._body()
        except (ValueError, json.JSONDecodeError) as exc:
            self._json(400, {"error": str(exc)})
            return
        if path == "/api/parse":
            try:
                g = parse_text(str(body.get("text", "")))
                check_puzzle(_flat(g))
            except ValueError as exc:
                self._json(400, {"error": str(exc)})
                return
            self._json(200, {"n": int(g.shape[0]), "cells": _flat(g)})
        elif path == "/api/solve":
            self._solve(body)
        elif path == "/api/stop":
            job = self.server.manager.jobs.get(str(body.get("job", "")))
            if job is None:
                self._json(404, {"error": "unknown job"})
                return
            job.stop.set()
            self._json(200, {"ok": True})
        else:
            self._json(404, {"error": "not found"})

    def _solve(self, body: dict) -> None:
        try:
            client = str(body.get("client") or "")
            if not client:
                raise ValueError("missing client id")
            solver = str(body.get("solver", "memetic"))
            if solver not in SOLVERS:
                raise ValueError(f"unknown solver {solver!r}")
            puzzle = check_puzzle(list(body.get("cells") or []))
            seed = int(body.get("seed", 0))
            limit = float(body.get("time_limit", 10))
            if not (0 < limit <= MAX_TIME_LIMIT):
                raise ValueError(f"time limit must be in (0, {MAX_TIME_LIMIT:g}] seconds")
        except (TypeError, ValueError) as exc:
            self._json(400, {"error": str(exc)})
            return
        try:
            job = self.server.manager.start(client, puzzle, solver, seed, limit)
        except _Busy as exc:
            self._json(409, {"error": str(exc)})
            return
        self._json(200, {"job": job.id})

    def _stream(self, job: Job) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        interval = 1.0 / STREAM_HZ
        seen, hist_sent, meta_sent, next_due = 0, 0, False, 0.0

        def emit(event: str, data: dict) -> None:
            self.wfile.write(f"event: {event}\ndata: {json.dumps(data)}\n\n".encode())

        with job.cond:
            job.subscribers += 1
        try:
            while True:
                # Coalesce: wait for the next frame slot, then send only the latest state.
                wait = next_due - time.monotonic()
                if wait > 0:  # ...but a finished (or stopped) run is reported at once
                    with job.cond:
                        job.cond.wait_for(lambda: job.done is not None, timeout=wait)
                with job.cond:
                    changed = job.cond.wait_for(
                        lambda s=seen, m=meta_sent: (
                            job.version != s
                            or job.done is not None
                            or (job.meta is not None and not m)
                        ),
                        timeout=10,
                    )
                    meta, state, version, done = job.meta, job.state, job.version, job.done
                if meta is not None and not meta_sent:
                    emit("start", {"job": job.id, "seed": job.seed, **meta})
                    meta_sent = True
                hist = job.history[hist_sent:]
                if version != seen and state is not None:
                    emit("progress", {**state, "hist_from": hist_sent, "hist": hist})
                    hist_sent += len(hist)
                    seen = version
                    # Fixed cadence: wake-up overhead (GIL hand-off from the solver
                    # thread) must not stretch the frame interval.
                    next_due = max(next_due + interval, time.monotonic() - interval / 2)
                if done is not None:
                    hist = job.history[hist_sent:]
                    emit("done", {**done, "hist_from": hist_sent, "hist": hist})
                    return
                if not changed:  # idle for 10 s: keep proxies and the browser from timing out
                    self.wfile.write(b": keep-alive\n\n")
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            with job.cond:
                job.subscribers -= 1
                orphaned = job.subscribers == 0 and job.done is None
            if orphaned:  # page closed or navigated away: don't burn CPU for nobody
                job.stop.set()


def make_server(host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    server.manager = JobManager()
    server.puzzle_json = json.dumps(_puzzle_sets()).encode()
    return server


def serve(host: str = "127.0.0.1", port: int = 8000, open_browser: bool = False) -> None:
    server = make_server(host, port)
    url = f"http://{host}:{server.server_address[1]}/"
    print(f"Sudoku GA demo running at {url}  (Ctrl+C to stop)", flush=True)
    if host not in ("127.0.0.1", "localhost", "::1"):
        print("warning: listening beyond localhost; there is no authentication", flush=True)
    if open_browser:
        import webbrowser

        webbrowser.open(url)
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        print("\nshutting down", flush=True)
    finally:
        for job in server.manager.active():
            job.stop.set()
        server.server_close()
