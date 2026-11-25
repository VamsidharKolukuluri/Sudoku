// Sudoku GA live demo. Plain JS, no build step. The solver runs in Python on the
// server; this page only renders the state it streams (Server-Sent Events).
"use strict";

const $ = (id) => document.getElementById(id);
const CLIENT = (crypto.randomUUID ? crypto.randomUUID() : String(Math.random()).slice(2));
const params = new URLSearchParams(location.search);

const S = {
  sets: [], puzzle: null, n: 9, b: 3, fixed: null, job: null, es: null,
  hist: [], pending: null, dirtyChart: false, running: false, solver: "memetic",
  cells: [], shownText: [], shownCls: [], stopAt: 0, lastGrid: null,
  rateTimes: [], lats: [], costWord: "conflicts",
};
const GA_SOLVERS = ["memetic", "no-ls", "no-prop", "plain"];
const GA_CHART_TITLE = $("chart-title").innerHTML;

// ------------------------------------------------------------------ theme
const THEMES = ["auto", "light", "dark"];
function applyTheme(t) {
  if (t === "auto") delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = t;
  $("theme").title = `Theme: ${t} (click to change)`;
  S.dirtyChart = true;
  requestAnimationFrame(frame);
}
let theme = params.get("theme") || (() => { try { return localStorage.getItem("theme"); } catch { return null; } })() || "auto";
applyTheme(theme);
$("theme").onclick = () => {
  theme = THEMES[(THEMES.indexOf(theme) + 1) % 3];
  try { localStorage.setItem("theme", theme); } catch { /* private mode */ }
  applyTheme(theme);
};

// ------------------------------------------------------------------ board
function buildBoard(n) {
  const b = Math.round(Math.sqrt(n));
  S.n = n; S.b = b;
  const board = $("board");
  board.style.setProperty("--n", n);
  board.classList.toggle("big", n >= 16);
  board.textContent = "";
  S.cells = []; S.shownText = []; S.shownCls = [];
  const frag = document.createDocumentFragment();
  for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
    const d = document.createElement("div");
    let cls = "c";
    if (c === n - 1) cls += " lc"; else if ((c + 1) % b === 0) cls += " br";
    if (r === n - 1) cls += " lr"; else if ((r + 1) % b === 0) cls += " bb";
    d.className = cls;
    d.dataset.base = cls;
    frag.appendChild(d);
    S.cells.push(d); S.shownText.push(""); S.shownCls.push(cls);
  }
  board.appendChild(frag);
  sizeBoard();
}
function sizeBoard() {
  const wrap = $("board").parentElement;
  const avail = Math.min(wrap.clientWidth - 36, window.innerHeight - 190);
  const cell = Math.max(14, Math.min(56, Math.floor(avail / S.n)));
  $("board").style.setProperty("--cell", cell + "px");
}
window.addEventListener("resize", sizeBoard);

function conflicts(g, n, b) {
  const bad = new Uint8Array(n * n);
  const mark = (idx) => {
    const seen = new Map();
    for (const i of idx) {
      const v = g[i];
      if (!v) continue;
      if (seen.has(v)) { bad[i] = 1; bad[seen.get(v)] = 1; } else seen.set(v, i);
    }
  };
  for (let k = 0; k < n; k++) {
    const row = [], col = [], box = [];
    const br = Math.floor(k / b) * b, bc = (k % b) * b;
    for (let j = 0; j < n; j++) {
      row.push(k * n + j); col.push(j * n + k);
      box.push((br + Math.floor(j / b)) * n + bc + (j % b));
    }
    mark(row); mark(col); mark(box);
  }
  return bad;
}

function renderGrid(g) {
  S.lastGrid = g;
  const n = S.n, p = S.puzzle, f = S.fixed;
  const bad = conflicts(g, n, S.b);
  for (let i = 0; i < n * n; i++) {
    const kind = p[i] ? " given" : (f && f[i]) ? " forced" : "";
    const cls = S.cells[i].dataset.base + kind + (bad[i] ? " bad" : "");
    const txt = g[i] ? String(g[i]) : "";
    if (S.shownText[i] !== txt) { S.cells[i].textContent = txt; S.shownText[i] = txt; }
    if (S.shownCls[i] !== cls) { S.cells[i].className = cls; S.shownCls[i] = cls; }
  }
}

// ------------------------------------------------------------------ chart
function drawChart() {
  const cv = $("chart"), dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth, h = cv.clientHeight;
  if (cv.width !== Math.round(w * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const css = getComputedStyle(document.documentElement);
  const ink = css.getPropertyValue("--muted"), line = css.getPropertyValue("--line");
  const L = 34, R = 8, T = 8, B = 20, pw = w - L - R, ph = h - T - B;
  ctx.font = "11px system-ui, sans-serif"; ctx.fillStyle = ink; ctx.strokeStyle = line; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(L, T); ctx.lineTo(L, T + ph); ctx.lineTo(L + pw, T + ph); ctx.stroke();
  const hist = S.hist;
  if (S.solver === "oracle") { ctx.fillText("The exact solver has no fitness curve: it searches,", L + 8, T + 20); ctx.fillText("it does not evolve.", L + 8, T + 36); return; }
  if (!hist.length) { ctx.fillText("Press Solve to start", L + 8, T + 20); return; }
  const len = hist.length;
  let ymax = 1;
  for (const v of hist) if (v > ymax) ymax = v;
  const xmax = Math.max(len - 1, 10);
  ctx.textAlign = "right";
  ctx.fillText(String(ymax), L - 5, T + 9); ctx.fillText("0", L - 5, T + ph);
  ctx.textAlign = "center";
  ctx.fillText("0", L, T + ph + 14); ctx.fillText(String(xmax), L + pw - 10, T + ph + 14);
  ctx.textAlign = "left";
  // One point per pixel column (the min of its bucket) keeps long runs cheap to draw.
  const cols = Math.min(len, Math.max(1, Math.floor(pw)));
  const xs = [], cur = [], best = [];
  let run = Infinity;
  for (let k = 0; k < cols; k++) {
    const a = Math.floor(k * len / cols), z = Math.max(a + 1, Math.floor((k + 1) * len / cols));
    let m = Infinity;
    for (let i = a; i < z; i++) if (hist[i] < m) m = hist[i];
    run = Math.min(run, m);
    xs.push(L + (a / xmax) * pw); cur.push(T + ph - (m / ymax) * ph); best.push(T + ph - (run / ymax) * ph);
  }
  const plot = (ys, color, width) => {
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.beginPath();
    ys.forEach((y, k) => (k ? ctx.lineTo(xs[k], y) : ctx.moveTo(xs[k], y)));
    ctx.stroke();
  };
  plot(cur, ink, 0.8);
  plot(best, css.getPropertyValue("--chart"), 2);
}

// ------------------------------------------------------------- live frame
function fmtTime(s) { return s == null ? "–" : s < 0.01 ? (s * 1000).toFixed(2) + " ms" : s < 1 ? (s * 1000).toFixed(0) + " ms" : s.toFixed(2) + " s"; }
function fmtInt(v) { return v == null ? "–" : Number(v).toLocaleString("en-US"); }

let framePending = false;
function schedule() { if (!framePending) { framePending = true; requestAnimationFrame(frame); } }
function frame() {
  framePending = false;
  const d = S.pending;
  if (d) {
    S.pending = null;
    renderGrid(d.grid);
    if (d.phase === "reference") {
      $("s-best").textContent = d.best;
      status((d.solved ? `Solved in ${fmtTime(d.elapsed)}` : `Not solved within the time limit`) + "; now timing the exact baseline on the same puzzle (up to 10 s)…", d.solved ? "ok" : "");
    } else if (d.generation != null) { $("s-gen").textContent = fmtInt(d.generation); $("s-best").textContent = d.best; $("s-evals").textContent = fmtInt(d.evals); }
    else { $("s-gen").textContent = fmtInt(d.nodes); }
    if (d.phase !== "reference") $("s-time").textContent = fmtTime(d.elapsed);
    if (d.t) {
      // setTimeout(0) after the rAF callback runs after this frame is painted.
      setTimeout(() => { measure(Date.now() - d.t); }, 0);
    }
  }
  if (S.dirtyChart) { S.dirtyChart = false; drawChart(); }
}
function measure(lat) {
  const now = performance.now();
  S.rateTimes.push(now);
  while (S.rateTimes.length && now - S.rateTimes[0] > 1000) S.rateTimes.shift();
  S.lats.push(lat); if (S.lats.length > 90) S.lats.shift();
  const sorted = [...S.lats].sort((a, b) => a - b);
  const med = sorted[Math.floor(sorted.length / 2)], p95 = sorted[Math.floor(sorted.length * 0.95)];
  const rate = S.rateTimes.length;
  $("link").textContent = `Live link: ${rate} updates/s · solver state → screen ${Math.round(med)} ms median, ${Math.round(p95)} ms p95`;
  Object.assign(document.body.dataset, { rate, latMedian: Math.round(med), latP95: Math.round(p95), updates: (+document.body.dataset.updates || 0) + 1 });
}

// --------------------------------------------------------------- puzzles
function setOptions(sel, items) {
  sel.textContent = "";
  for (const [value, label] of items) { const o = document.createElement("option"); o.value = value; o.textContent = label; sel.appendChild(o); }
}
function currentSet() { return S.sets.find((s) => s.id === $("set").value); }
function choosePuzzle() {
  const set = currentSet();
  if (!set) return;
  loadPuzzle(set.puzzles[+$("puzzle").value].cells);
}
function loadPuzzle(cells) {
  stop();
  S.puzzle = cells; S.fixed = null; S.hist = []; S.lastGrid = null;
  const n = Math.round(Math.sqrt(cells.length));
  buildBoard(n);
  renderGrid(cells);
  const givens = cells.filter((v) => v).length;
  status(`${n}×${n} puzzle, ${givens} givens. Press Solve.`);
  for (const id of ["s-gen", "s-best", "s-evals", "s-time"]) $(id).textContent = "–";
  resetCompare();
  S.dirtyChart = true; schedule();
}
function status(text, cls = "") { const s = $("status"); s.textContent = text; s.className = "status " + cls; }
function resetCompare() {
  $("bar-ga").style.width = "0"; $("bar-ex").style.width = "0"; $("t-ga").textContent = "–"; $("t-ex").textContent = "–";
  $("verdict").textContent = "Run a solve to compare it with the 85-line exact baseline (backtracking DFS + MRV) on the same puzzle.";
}

$("set").onchange = () => {
  const set = currentSet();
  setOptions($("puzzle"), set.puzzles.map((p, i) => [i, p.label]));
  choosePuzzle();
};
$("puzzle").onchange = choosePuzzle;
function step(k) {
  const sel = $("puzzle"); if (!sel.options.length) return;
  sel.selectedIndex = (sel.selectedIndex + k + sel.options.length) % sel.options.length;
  choosePuzzle();
}
$("prev").onclick = () => step(-1);
$("next").onclick = () => step(1);
$("solver").onchange = () => { S.solver = $("solver").value; S.dirtyChart = true; schedule(); };

$("load-paste").onclick = async () => {
  $("paste-err").textContent = "";
  const r = await fetch("/api/parse", { method: "POST", body: JSON.stringify({ text: $("paste").value }) });
  const d = await r.json();
  if (!r.ok) { $("paste-err").textContent = d.error; return; }
  let custom = S.sets.find((s) => s.id === "custom");
  if (!custom) { custom = { id: "custom", name: "Your puzzles", puzzles: [] }; S.sets.push(custom); setOptions($("set"), S.sets.map((s) => [s.id, s.name])); }
  custom.puzzles.push({ label: `pasted #${custom.puzzles.length + 1} (${d.n}x${d.n})`, cells: d.cells });
  $("set").value = "custom";
  setOptions($("puzzle"), custom.puzzles.map((p, i) => [i, p.label]));
  $("puzzle").value = custom.puzzles.length - 1;
  loadPuzzle(d.cells);
};

// ------------------------------------------------------------ solve/stop
function setRunning(on) {
  S.running = on;
  $("solve").disabled = on; $("stop").disabled = !on;
  for (const id of ["solver", "seed", "limit"]) $(id).disabled = on;
}

async function solve() {
  if (S.running || !S.puzzle) return;
  S.solver = $("solver").value;
  $("l-gen").textContent = S.solver === "oracle" ? "Search nodes" : "Generation";
  S.hist = []; S.fixed = null; S.rateTimes = []; S.lats = []; document.body.dataset.updates = 0;
  renderGrid(S.puzzle); resetCompare();
  S.dirtyChart = true; schedule();
  setRunning(true);
  status("Starting…");
  const body = { client: CLIENT, cells: S.puzzle, solver: S.solver, seed: +$("seed").value || 0, time_limit: +$("limit").value || 10 };
  let r;
  try { r = await fetch("/api/solve", { method: "POST", body: JSON.stringify(body) }); }
  catch { setRunning(false); status("Cannot reach the server. Is `sudoku-ga web` still running?", "bad"); return; }
  const d = await r.json();
  if (!r.ok) { setRunning(false); status(d.error, "bad"); return; }
  S.job = d.job;
  const es = new EventSource(`/api/stream?job=${d.job}`);
  S.es = es;
  es.addEventListener("start", (e) => {
    const m = JSON.parse(e.data);
    S.fixed = m.solver === "oracle" ? null : m.fixed.map((v, i) => (v && !S.puzzle[i] ? 1 : 0));
    const forced = S.fixed ? S.fixed.reduce((a, v) => a + v, 0) : 0;
    const ga = GA_SOLVERS.includes(m.solver);
    if (m.solver !== "oracle") {
      $("l-gen").textContent = m.iter_label || "Generation";
      $("l-best").textContent = m.cost_label || "Conflicts";
      S.costWord = (m.cost_label || "conflicts").toLowerCase();
      $("chart-title").innerHTML = ga ? GA_CHART_TITLE
        : `Best cost vs ${(m.iter_label || "iteration").toLowerCase()} <small>(${S.costWord}, 0 = solved · bold: best so far · thin: current)</small>`;
    }
    $("bar-ga-label").textContent = ga ? "Genetic algorithm" : (m.label || m.solver).replace(/ \(.*\)$/, "");
    const verb = ga ? "Evolving" : "Searching";
    status(m.solver === "oracle" ? "Exact baseline searching…" : `${verb}… (${forced} cell${forced === 1 ? "" : "s"} fixed by propagation)`);
    renderGrid(m.fixed);
  });
  es.addEventListener("progress", (e) => {
    const p = JSON.parse(e.data);
    addHist(p);
    S.pending = p; schedule();
  });
  es.addEventListener("done", (e) => { es.close(); finish(JSON.parse(e.data)); });
  es.onerror = () => {
    if (S.es !== es) return;
    es.close(); S.es = null; setRunning(false);
    status("Lost the connection to the server.", "bad");
  };
}
function addHist(p) {
  if (!p.hist) return;
  S.hist.length = p.hist_from;
  for (const v of p.hist) S.hist.push(v);
  S.dirtyChart = true;
}

function finish(d) {
  S.es = null; setRunning(false);
  addHist(d);
  S.pending = null;
  if (d.error) { status("Solver error: " + d.error, "bad"); return; }
  renderGrid(d.grid);
  if (d.generations != null) { $("s-gen").textContent = fmtInt(d.generations); $("s-best").textContent = d.best; $("s-evals").textContent = fmtInt(d.evals); }
  else $("s-gen").textContent = fmtInt(d.nodes);
  $("s-time").textContent = fmtTime(d.seconds);
  const stopMs = S.stopAt ? Math.round(performance.now() - S.stopAt) : null;
  S.stopAt = 0;
  if (d.solved) status(d.by_propagation ? `Solved by propagation alone in ${fmtTime(d.seconds)}, no evolution needed` : `Solved in ${fmtTime(d.seconds)}` + (d.generations != null ? ` after ${fmtInt(d.generations)} generation${d.generations === 1 ? "" : "s"}` : ""), "ok");
  else if (d.stopped) status(`Stopped${stopMs != null ? ` (${stopMs} ms after pressing Stop)` : ""}. Best: ${d.best ?? "–"} ${S.costWord}`);
  else status(d.generations != null ? `Not solved within the time limit. Best: ${d.best} ${S.costWord}` : "No solution: the puzzle is inconsistent", "bad");
  compare(d);
  S.dirtyChart = true; schedule();
}

function compare(d) {
  const ex = d.oracle;
  if (S.solver === "oracle") {
    $("t-ex").textContent = fmtTime(ex.seconds); $("bar-ex").style.width = "100%";
    $("verdict").textContent = `Exact search: ${fmtInt(ex.nodes)} nodes. Now try the GA on the same puzzle.`;
    return;
  }
  const ga = d.seconds, top = Math.max(ga, ex.seconds) || 1;
  $("t-ga").textContent = fmtTime(ga) + (d.solved ? "" : " ✗");
  $("t-ex").textContent = ex.solved ? fmtTime(ex.seconds) : "capped";
  $("bar-ga").style.width = (100 * ga / top) + "%";
  $("bar-ex").style.width = (100 * ex.seconds / top) + "%";
  let v;
  if (!GA_SOLVERS.includes(S.solver)) {
    const k = ga / (ex.seconds || 1e-9);
    if (d.by_propagation) v = "Constraint propagation alone solved this one.";
    else if (d.solved && !ex.solved) v = `Solved, while the exact baseline (DFS + MRV) did not finish within its ${fmtTime(ex.seconds)} cap.`;
    else if (d.solved) v = k >= 1.5 ? `The exact baseline was ${k >= 10 ? Math.round(k).toLocaleString("en-US") : k.toFixed(1)}× faster here.` : k <= 1 / 1.5 ? `${(1 / k).toFixed(1)}× faster than the exact baseline (DFS + MRV) on this puzzle.` : "About as fast as the exact baseline.";
    else if (d.stopped) v = ex.solved ? `Stopped early. The exact baseline needs ${fmtTime(ex.seconds)} for this puzzle.` : "Stopped early.";
    else v = ex.solved ? `Not solved in time; the exact baseline needs ${fmtTime(ex.seconds)}.` : "Neither this solver nor the exact baseline (capped) finished.";
    $("verdict").textContent = v;
    return;
  }
  if (d.by_propagation) v = "Constraint propagation alone solved this one; the GA never had to evolve.";
  else if (d.solved && ex.seconds > 0) {
    const k = ga / ex.seconds;
    v = k >= 1.5 ? `The exact solver was ${k >= 10 ? Math.round(k).toLocaleString("en-US") : k.toFixed(1)}× faster. A GA is a study in search design, not the right tool for Sudoku.` : "Both solved it in about the same time; try a top95 puzzle.";
  } else if (d.stopped) v = `Stopped early. The exact solver needs ${fmtTime(ex.seconds)} for this puzzle.`;
  else v = `The GA got stuck (${d.best} conflicts left, a typical local optimum); the exact solver needs ${fmtTime(ex.seconds)}.`;
  $("verdict").textContent = v;
}

async function stop() {
  if (!S.running || !S.job) return;
  S.stopAt = performance.now();
  status("Stopping…");
  try { await fetch("/api/stop", { method: "POST", body: JSON.stringify({ job: S.job }) }); } catch { /* the stream will report */ }
}

function reset() {
  if (S.running) { stop(); }
  if (S.es) { S.es.close(); S.es = null; setRunning(false); }
  if (S.puzzle) loadPuzzle(S.puzzle);
}

$("controls").onsubmit = (e) => { e.preventDefault(); solve(); };
$("stop").onclick = stop;
$("reset").onclick = reset;
document.addEventListener("keydown", (e) => {
  const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName);
  if (e.key === "Escape") { stop(); return; }
  if (typing || e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.key === "Enter" && e.target.tagName !== "BUTTON") { e.preventDefault(); solve(); }
  else if (e.key === "r" || e.key === "R") reset();
  else if (e.key === "[") step(-1);
  else if (e.key === "]") step(1);
});

// ------------------------------------------------------------------ boot
(async function boot() {
  const [sets, solvers] = await Promise.all([fetch("/api/puzzles").then((r) => r.json()), fetch("/api/solvers").then((r) => r.json())]);
  S.sets = sets;
  setOptions($("solver"), solvers.map((s) => [s.id, s.name]));
  setOptions($("set"), sets.map((s) => [s.id, s.name]));
  // Default: a puzzle the GA has to work on but usually solves quickly.
  const want = params.get("set") || "easy50";
  if (sets.some((s) => s.id === want)) $("set").value = want;
  const set = currentSet() || sets[0];
  if (!set) { status("No bundled puzzles found; paste one instead."); return; }
  setOptions($("puzzle"), set.puzzles.map((p, i) => [i, p.label]));
  const idx = params.has("i") ? +params.get("i") : (set.id === "easy50" ? 6 : 0);
  $("puzzle").value = Math.min(Math.max(idx, 0), set.puzzles.length - 1);
  if (params.get("solver")) $("solver").value = params.get("solver");
  if (params.get("seed")) $("seed").value = params.get("seed");
  if (params.get("limit")) $("limit").value = params.get("limit");
  S.solver = $("solver").value;
  choosePuzzle();
  $("solve").focus();
  if (params.get("autorun")) {
    await solve();
    // ?freeze=MS (for screenshots): detach from the stream mid-run so the page goes idle.
    const ms = +params.get("freeze");
    if (ms) setTimeout(() => { if (S.es) { S.es.close(); S.es = null; setRunning(false); } }, ms);
  }
})();
