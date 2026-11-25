"""Browser-demo server: endpoints, streaming, Stop, one solve per client.

Uses a real server on an ephemeral port. Time limits are short and every
timing check is a generous upper bound, so the tests are not timing-flaky.
"""

from __future__ import annotations

import http.client
import json
import socket
import threading
import time

import numpy as np
import pytest

from sudoku_ga import is_solution
from sudoku_ga.web import ROOT, STREAM_HZ, make_server


@pytest.fixture(scope="module")
def server():
    srv = make_server("127.0.0.1", 0)
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    yield srv
    for job in srv.manager.active():
        job.stop.set()
    srv.shutdown()
    srv.server_close()


def _conn(srv, timeout=20):
    return http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=timeout)


def get(srv, path):
    c = _conn(srv)
    c.request("GET", path)
    r = c.getresponse()
    return r.status, r.getheader("Content-Type"), r.read()


def post(srv, path, obj):
    c = _conn(srv)
    c.request("POST", path, body=json.dumps(obj) if not isinstance(obj, bytes) else obj)
    r = c.getresponse()
    return r.status, json.loads(r.read())


def events(srv, job, on_event=None):
    """Read the SSE stream to the end; return [(event, data, arrival_time)]."""
    c = _conn(srv)
    c.request("GET", f"/api/stream?job={job}")
    r = c.getresponse()
    assert r.status == 200
    assert r.getheader("Content-Type") == "text/event-stream"
    out, ev = [], None
    while True:
        line = r.fp.readline().decode()
        if not line:
            break
        if line.startswith("event:"):
            ev = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            out.append((ev, json.loads(line[5:]), time.monotonic()))
            if on_event:
                on_event(ev, out[-1][1])
            if ev == "done":
                break
    c.close()
    return out


def solve(srv, puzzle, client="t", **kw):
    body = {"client": client, "cells": np.asarray(puzzle).ravel().tolist(), **kw}
    return post(srv, "/api/solve", body)


@pytest.fixture(scope="module")
def easy_ga(easy):
    return easy[5]  # not finished by propagation; the GA needs ~100 generations


def test_static_and_catalogue(server):
    status, ctype, body = get(server, "/")
    assert status == 200 and ctype.startswith("text/html") and b"/static/app.js" in body
    for path in ("/static/app.js", "/static/style.css"):
        assert get(server, path)[0] == 200
    assert get(server, "/static/../web.py")[0] == 404
    status, _, body = get(server, "/api/puzzles")
    sets = {s["id"]: s for s in json.loads(body)}
    assert {"repo", "easy50", "top95"} <= set(sets)
    assert len(sets["top95"]["puzzles"]) == 95
    sizes = {len(p["cells"]) for p in sets["repo"]["puzzles"]}
    assert sizes == {81, 256, 625}
    sizes = {len(p["cells"]) for p in sets["large"]["puzzles"]}
    assert sizes == {16**2, 25**2, 36**2, 49**2}
    solvers = {s["id"]: s["name"] for s in json.loads(get(server, "/api/solvers")[2])}
    assert {"memetic", "no-ls", "no-prop", "plain", "oracle", "aco", "sa", "abc"} <= set(solvers)
    assert {"h-restarts", "h-guided-restarts", "h-portfolio-shared"} <= set(solvers)
    assert solvers["oracle"] == "Exact baseline (backtracking DFS + MRV)"
    assert next(iter(solvers)) == "memetic"  # the page's default solver


def test_parse(server):
    line = "4.....8.5.3..........7......2.....6.....8.4......1.......6.3.7.5..2.....1.4......"
    status, d = post(server, "/api/parse", {"text": line})
    assert status == 200 and d["n"] == 9 and d["cells"][0] == 4 and d["cells"][1] == 0
    inst = (ROOT / "instances" / "instance-11.txt").read_text()
    status, d = post(server, "/api/parse", {"text": inst})
    assert status == 200 and d["n"] == 25
    assert post(server, "/api/parse", {"text": "123"})[0] == 400
    assert post(server, "/api/parse", {"text": "11" + "." * 79})[0] == 400  # repeated given


def test_bad_requests(server, easy_ga):
    assert post(server, "/api/solve", b"not json")[0] == 400
    assert solve(server, easy_ga, solver="nope")[0] == 400
    assert solve(server, easy_ga, time_limit=0)[0] == 400
    assert solve(server, easy_ga, time_limit=10_000)[0] == 400
    assert solve(server, easy_ga, client="")[0] == 400
    assert post(server, "/api/solve", {"client": "x", "cells": [1, 2, 3]})[0] == 400
    assert post(server, "/api/stop", {"job": "missing"})[0] == 404
    assert get(server, "/api/stream?job=missing")[0] == 404


def test_ga_solve_streams_progress_then_done(server, easy_ga):
    status, d = solve(server, easy_ga, client="ga", solver="memetic", seed=0, time_limit=20)
    assert status == 200
    evs = events(server, d["job"])
    kinds = [e for e, _, _ in evs]
    assert kinds[0] == "start" and kinds[-1] == "done"
    assert "progress" in kinds
    start, done = evs[0][1], evs[-1][1]
    assert start["n"] == 9 and len(start["fixed"]) == 81
    for _, p, _ in evs[1:-1]:
        assert len(p["grid"]) == 81 and p["best"] >= 0 and "t" in p
        assert p.get("phase") == "reference" or p["evals"] > 0  # final grid, oracle timing
    assert done["solved"] and done["valid"] and not done["stopped"]
    grid = np.array(done["grid"]).reshape(9, 9)
    assert is_solution(grid, easy_ga)
    # The incremental fitness history reassembles to one value per generation.
    hist: list[int] = []
    for _, p, _ in evs[1:]:
        del hist[p["hist_from"] :]
        hist += p["hist"]
    assert len(hist) == done["generations"] and hist[-1] == 0
    assert done["oracle"]["solved"] and done["oracle"]["seconds"] >= 0


def test_propagation_only_and_oracle(server, instances):
    status, d = solve(server, instances[10], client="p", time_limit=5)  # 25x25
    done = events(server, d["job"])[-1][1]
    assert done["solved"] and done["by_propagation"] and done["generations"] == 0
    status, d = solve(server, instances[0], client="o", solver="oracle", time_limit=5)
    evs = events(server, d["job"])
    assert evs[0][0] == "start" and evs[-1][0] == "done"
    done = evs[-1][1]
    assert done["solved"] and done["valid"] and done["nodes"] >= 1


def test_one_solve_per_client_and_stop(server, top95):
    hard = top95[12]
    status, d = solve(server, hard, client="busy", time_limit=60)
    assert status == 200
    job = d["job"]
    assert solve(server, hard, client="busy", time_limit=60)[0] == 409
    status2, d2 = solve(server, hard, client="other", time_limit=60)
    assert status2 == 200
    post(server, "/api/stop", {"job": d2["job"]})

    stopped_at = {}

    def on_event(ev, data):
        if ev == "progress" and not stopped_at:
            stopped_at["t"] = time.monotonic()
            assert post(server, "/api/stop", {"job": job})[0] == 200

    evs = events(server, job, on_event)
    done = evs[-1][1]
    assert done["stopped"] and not done["solved"] and done["best"] > 0
    assert evs[-1][2] - stopped_at["t"] < 10  # generous: real figure is tens of ms
    events(server, d2["job"])
    # Finished, so the same client may start again.
    status, d3 = solve(server, hard, client="busy", time_limit=0.2)
    assert status == 200
    assert events(server, d3["job"])[-1][0] == "done"


def test_stream_is_throttled(server, top95):
    status, d = solve(server, top95[12], client="rate", time_limit=1.5)
    evs = events(server, d["job"])
    prog = [t for e, _, t in evs if e == "progress"]
    done = evs[-1][1]
    assert done["generations"] > len(prog)  # coalesced, not one event per generation
    span = max(evs[-1][2] - evs[0][2], 0.1)
    assert len(prog) <= STREAM_HZ * span * 1.5 + 5


def test_disconnect_stops_orphaned_solve(server, top95):
    status, d = solve(server, top95[12], client="gone", time_limit=60)
    sock = socket.create_connection(("127.0.0.1", server.server_address[1]), timeout=20)
    sock.sendall(f"GET /api/stream?job={d['job']} HTTP/1.0\r\n\r\n".encode())
    assert sock.recv(64).startswith(b"HTTP/1.0 200")
    sock.close()  # the tab went away
    job = server.manager.jobs[d["job"]]
    deadline = time.monotonic() + 15
    while job.done is None and time.monotonic() < deadline:
        time.sleep(0.05)
    assert job.done is not None and job.done["stopped"]


@pytest.mark.parametrize(
    "solver", ["aco", "sa", "abc", "h-restarts", "h-guided-restarts", "h-prop-guided-restarts"]
)
def test_new_solvers_stream_and_solve(server, top95, solver):
    status, d = solve(server, top95[12], client=f"m-{solver}", solver=solver, time_limit=30)
    assert status == 200
    evs = events(server, d["job"])
    start, done = evs[0][1], evs[-1][1]
    assert evs[0][0] == "start" and evs[-1][0] == "done"
    assert start["cost_label"] and start["iter_label"] and len(start["fixed"]) == 81
    for _, p, _ in evs[1:-1]:
        assert len(p["grid"]) == 81 and p["best"] >= 0
    if done["solved"]:  # SA/ABC may not solve this hard puzzle in 30 s
        assert done["valid"] and is_solution(np.array(done["grid"]).reshape(9, 9), top95[12])
    else:
        assert solver in ("sa", "abc")


@pytest.mark.parametrize("solver", ["aco", "h-portfolio-shared", "h-prop-guided-restarts"])
def test_stop_is_fast_on_49x49(server, solver):
    status, _, body = get(server, "/api/puzzles")
    large = next(s for s in json.loads(body) if s["id"] == "large")
    cells = next(p["cells"] for p in large["puzzles"] if len(p["cells"]) == 49 * 49)
    status, d = solve(server, cells, client=f"big-{solver}", solver=solver, time_limit=60)
    assert status == 200
    stopped_at = {}

    def on_event(ev, data):
        if ev == "progress" and not stopped_at:
            stopped_at["t"] = time.monotonic()
            post(server, "/api/stop", {"job": d["job"]})

    evs = events(server, d["job"], on_event)
    done = evs[-1][1]
    if done["solved"]:
        return  # solved before the first progress event could stop it
    assert done["stopped"]
    assert evs[-1][2] - stopped_at["t"] < 3  # real figure: tens of ms
