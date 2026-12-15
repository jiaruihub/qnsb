"""X6: how accurate can one estimation request be while the mean drifts?

Question.  The paper's rates come from one trade-off: a longer estimation
request averages away more noise but sees more drift.  Figure 2 prices
requests with the cost model (sigma / eps calls for quantum, (sigma / eps)^2
for classical).  X6 checks the trade-off on exact amplitude-estimation
circuits instead, request by request, and measures how long the best request
runs, in oracle calls, which is rounds.

Design, fixed on 2026-12-06:

* Two-point rewards, sigma = 1/2; the mean rises at v per oracle call,
  mu_t = mu_0 + v t; one call per round.
* Error of a request: the (1 - alpha)-quantile, alpha = 0.01, of
  max_t |mu_hat - mu_t| over the request's rounds (Lemma 2's quantity; no
  estimator does better than v (L - 1) / 2 on it).  Worst case over 26
  starting means mu_0 in [0.25, 0.50] (the lower half of Proposition 1's band
  |mu - 1/2| <= sigma / 2, drifting up).
* Quantum request: canonical amplitude estimation with M = 2^m, m = 2..18,
  median of R in {1, 3, ..., 21} votes; L = R (2M - 1) calls.  Exact law
  (qnsb.request_accuracy, qubit completion).
* Classical request: sample mean of n draws, n on an eighth-octave grid;
  exact Poisson-binomial law up to n = 4096, Edgeworth expansion beyond.
* Drift rates v = 10^-3 .. 10^-9 in quarter decades (25 values).
* Each side's design is chosen per v to minimise the worst-case error.
  Designs are evaluated in order of length and skipped once their drift floor
  v (L - 1) / 2 exceeds 10 times the best error found so far (they cannot be
  best and lie off the figure's range), or once v (L - 1) > 0.45 (keeps every
  mean inside [0, 1]).

Reported: per v the best error, design and length of each side, their ratio;
log-log slopes of the best error (theory: 1/2 quantum, 1/3 classical) and of
the best length (theory: -1/2 and -2/3); the drift rate where the two sides
cross; and the length of the best request relative to the cost model's
sigma / eps and (sigma / eps)^2.

Cost: about 2.5 core-minutes for the full design (21 s with 8 workers on an
Apple M4 Pro).

    python experiments/x6_request_accuracy.py --smoke          # seconds
    python experiments/x6_request_accuracy.py                  # full design
    python experiments/x6_request_accuracy.py --analyze        # summary

Rows are appended to results/x6/x6_requests.partial.csv as jobs finish;
rerunning skips finished jobs.  The figures are drawn by
experiments/fig2_four_panel.py and experiments/fig_appendix_window_time.py.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from qnsb import request_accuracy as A  # noqa: E402
from qnsb import rowlog as RL  # noqa: E402

OUT = os.path.join(os.environ.get("QNSB_RESULTS", os.path.join(ROOT, "results")), "x6")
SIGMA = 0.5
ALPHA = 0.01
D_MAX = 0.45
PLOT_FACTOR = 10.0
FULL = {
    "vs": tuple(float(10.0 ** (-k / 4)) for k in range(12, 37)),
    "mu0s": tuple(float(x) for x in np.round(np.linspace(0.25, 0.50, 26), 4)),
    "ms": tuple(range(2, 19)),
    "Rs": tuple(range(1, 22, 2)),
    "n_steps": 8,                      # classical lengths per octave
}
SMOKE = {
    "vs": (1e-4, 1e-6),
    "mu0s": (0.31, 0.37, 0.43),
    "ms": tuple(range(2, 15)),
    "Rs": (1, 3, 5, 9),
    "n_steps": 2,
}
FIELDS = ("side", "v", "mu0", "m", "R", "length", "err", "job_rows")
ID_FIELDS = ("side", "v", "mu0", "m", "R", "length")


def classical_lengths(n_steps, n_max):
    out, k = [], 0
    while True:
        n = int(round(2 ** (k / n_steps)))
        if n > n_max:
            return out
        if not out or n > out[-1]:
            out.append(n)
        k += 1


# ----------------------------------------------------------------------------
# One job: every design of one side at one drift rate
# ----------------------------------------------------------------------------


def _floor(v, L):
    return v * (L - 1) / 2.0


def _quantum_job(v, grid):
    rows, best = [], math.inf
    for m in grid["ms"]:
        Rs = [R for R in grid["Rs"]
              if v * (A.quantum_length(m, R) - 1) <= D_MAX
              and _floor(v, A.quantum_length(m, R)) <= PLOT_FACTOR * best]
        if not Rs:
            break
        worst = defaultdict(float)
        for mu0 in grid["mu0s"]:
            for R, e in A.quantum_errors(v, mu0, m, Rs, SIGMA, ALPHA).items():
                rows.append({"side": "quantum", "v": repr(v), "mu0": repr(mu0), "m": m, "R": R,
                             "length": A.quantum_length(m, R), "err": repr(e)})
                worst[R] = max(worst[R], e)
        best = min(best, min(worst.values()))
    return rows


def _classical_job(v, grid):
    rows, best = [], math.inf
    for n in classical_lengths(grid["n_steps"], int(D_MAX / v) + 1):
        if v * (n - 1) > D_MAX or _floor(v, n) > PLOT_FACTOR * best:
            break
        worst = 0.0
        for mu0 in grid["mu0s"]:
            e = A.classical_error(v, mu0, n, SIGMA, ALPHA)
            rows.append({"side": "classical", "v": repr(v), "mu0": repr(mu0), "m": 0, "R": 0,
                         "length": n, "err": repr(e)})
            worst = max(worst, e)
        best = min(best, worst)
    return rows


def _job(side, v, grid):
    t0 = time.time()
    rows = (_quantum_job if side == "quantum" else _classical_job)(v, grid)
    for r in rows:
        r["job_rows"] = len(rows)
    return side, v, rows, time.time() - t0


# ----------------------------------------------------------------------------
# Reading results
# ----------------------------------------------------------------------------


def read(path_):
    """Rows of complete jobs, parsed.  A job is complete when all the rows it
    announced (job_rows) are present."""
    raw, skipped, repeated = RL.read_rows(path_, ID_FIELDS)
    by_job = defaultdict(list)
    for r in raw:
        try:
            row = {"side": r["side"], "v": float(r["v"]), "mu0": float(r["mu0"]),
                   "m": int(r["m"]), "R": int(r["R"]), "length": int(r["length"]),
                   "err": float(r["err"]), "job_rows": int(r["job_rows"])}
        except (ValueError, KeyError):
            skipped += 1
            continue
        by_job[(row["side"], row["v"])].append(row)
    rows, partial = [], 0
    for key, rs in by_job.items():
        if len(rs) == rs[0]["job_rows"]:
            rows.extend(rs)
        else:
            partial += 1
    if skipped or repeated or partial:
        print(f"[x6] {os.path.basename(path_)}: ignored {skipped} unreadable rows, "
              f"{repeated} repeated rows and {partial} incomplete jobs", flush=True)
    return rows


def worst_case(rows):
    """Worst case over starting means: {(side, v): {(m, R, length): err}}.
    Designs missing a starting mean are dropped."""
    n_mu = defaultdict(set)
    worst = defaultdict(dict)
    for r in rows:
        key, design = (r["side"], r["v"]), (r["m"], r["R"], r["length"])
        n_mu[key].add(r["mu0"])
        worst[key].setdefault(design, []).append(r["err"])
    out = {}
    for key, designs in worst.items():
        need = len(n_mu[key])
        out[key] = {d: max(es) for d, es in designs.items() if len(es) == need}
    return out


def best_designs(rows):
    """{side: [(v, err, (m, R, length)), ...]} sorted by v."""
    out = defaultdict(list)
    for (side, v), designs in worst_case(rows).items():
        d, e = min(designs.items(), key=lambda kv: (kv[1], kv[0][2]))
        out[side].append((v, e, d))
    return {s: sorted(xs) for s, xs in out.items()}


def u_curve(rows, side, v):
    """Error against request length at drift rate v (worst case over starting
    means).  Quantum: the best design's vote count R, every grid size M."""
    designs = worst_case(rows)[(side, v)]
    if side == "classical":
        pts = sorted((d[2], e) for d, e in designs.items())
    else:
        (m_b, R_b, _), _ = min(designs.items(), key=lambda kv: (kv[1], kv[0][2]))
        pts = sorted((d[2], e) for d, e in designs.items() if d[1] == R_b)
    return np.array([p[0] for p in pts], float), np.array([p[1] for p in pts], float)


def slope(x, y):
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def crossover(best):
    """Drift rate where the classical/quantum error ratio crosses 1 (log
    interpolation), or None."""
    q = {v: e for v, e, _ in best["quantum"]}
    c = {v: e for v, e, _ in best["classical"]}
    vs = sorted(set(q) & set(c))
    r = [math.log(c[v] / q[v]) for v in vs]
    for i in range(len(vs) - 1):
        if (r[i] > 0) != (r[i + 1] > 0):
            a, b = math.log(vs[i]), math.log(vs[i + 1])
            return math.exp(a + (b - a) * r[i] / (r[i] - r[i + 1]))
    return None


# ----------------------------------------------------------------------------
# Running and summarising
# ----------------------------------------------------------------------------


def run(workers=None, smoke=False):
    grid = SMOKE if smoke else FULL
    out = OUT + ("_smoke" if smoke else "")
    os.makedirs(out, exist_ok=True)
    partial = os.path.join(out, "x6_requests.partial.csv")
    cut = RL.repair_tail(partial)
    if cut:
        print(f"[x6] removed a partial last line ({cut} bytes)", flush=True)
    done = {(r["side"], r["v"]) for r in read(partial)}
    todo = [(s, v) for v in grid["vs"] for s in ("quantum", "classical") if (s, v) not in done]
    todo.sort(key=lambda j: (j[0] != "quantum", j[1]))       # slow drift is the heaviest
    workers = workers or max(1, min(8, (os.cpu_count() or 2) - 1))
    print(f"[x6] {2 * len(grid['vs'])} jobs, {2 * len(grid['vs']) - len(todo)} done, "
          f"{len(todo)} to run on {workers} workers", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_job, s, v, grid) for s, v in todo]
        for fut in as_completed(futs):
            side, v, rows, secs = fut.result()
            RL.append_rows(partial, FIELDS, rows)
            print(f"[x6] {side:9s} v={v:.2e}: {len(rows)} rows in {secs:.1f}s "
                  f"({time.time() - t0:.0f}s)", flush=True)
    print("[x6] done", flush=True)


def summary(rows, out):
    best = best_designs(rows)
    q, c = best["quantum"], best["classical"]
    L = []
    L.append("# X6: accuracy of one estimation request under drift\n")
    L.append(f"Two-point rewards, sigma = {SIGMA}; error = {1 - ALPHA:.0%} quantile of "
             "max_t |mu_hat - mu_t| over the request, worst case over the starting means. "
             "Lengths are oracle calls (rounds). Both sides tuned per drift rate.\n")
    L.append("| v | quantum error | M | R | length | classical error | length | "
             "classical / quantum |")
    L.append("|---|---|---|---|---|---|---|---|")
    cq = dict((v, (e, d)) for v, e, d in q)
    cc = dict((v, (e, d)) for v, e, d in c)
    for v in sorted(set(cq) | set(cc)):
        eq, dq = cq.get(v, (math.nan, (0, 0, 0)))
        ec, dc = cc.get(v, (math.nan, (0, 0, 0)))
        L.append(f"| {v:.2e} | {eq:.3e} | 2^{dq[0]} | {dq[1]} | {dq[2]:,} | {ec:.3e} | "
                 f"{dc[2]:,} | {ec / eq:.2f} |")
    vq = np.array([v for v, _, _ in q])
    vc = np.array([v for v, _, _ in c])
    L.append("")
    L.append("**Slopes** (log-log least squares over every drift rate):\n")
    L.append(f"- best error against v: quantum {slope(vq, [e for _, e, _ in q]):.3f} "
             f"(theory 1/2), classical {slope(vc, [e for _, e, _ in c]):.3f} (theory 1/3);")
    L.append(f"- best length against v: quantum {slope(vq, [d[2] for _, _, d in q]):.3f} "
             f"(theory -1/2), classical {slope(vc, [d[2] for _, _, d in c]):.3f} "
             "(theory -2/3).")
    half = vq <= 1e-6
    if half.sum() >= 3:
        L.append(f"- over v <= 1e-6 only: quantum error slope "
                 f"{slope(vq[half], np.array([e for _, e, _ in q])[half]):.3f}, classical "
                 f"{slope(vc[vc <= 1e-6], np.array([e for _, e, _ in c])[vc <= 1e-6]):.3f}.")
    x = crossover(best)
    L.append("")
    L.append("**Crossover.** " + (f"The two sides are equally accurate at v = {x:.2e}; "
                                  "quantum requests are more accurate below it."
                                  if x else "The sides do not cross on this grid."))
    ratios = [cc[v][0] / cq[v][0] for v in sorted(set(cq) & set(cc))]
    L.append(f"The classical/quantum error ratio runs from {ratios[0]:.2f} (slowest drift) "
             f"to {ratios[-1]:.2f} (fastest).")
    L.append("")
    L.append("**Length of the best request relative to the cost model** "
             "(Figure 2 prices accuracy eps at sigma/eps quantum and (sigma/eps)^2 classical "
             "calls):\n")
    kq = [d[2] * e / SIGMA for _, e, d in q]
    kc = [d[2] * (e / SIGMA) ** 2 for _, e, d in c]
    L.append(f"- quantum: L* = ({min(kq):.1f} to {max(kq):.1f}) x sigma/eps*;")
    L.append(f"- classical: n* = ({min(kc):.1f} to {max(kc):.1f}) x (sigma/eps*)^2.")
    text = "\n".join(L) + "\n"
    with open(os.path.join(out, "x6_summary.md"), "w") as f:
        f.write(text)
    return text


def analyze(smoke=False):
    out = OUT + ("_smoke" if smoke else "")
    print(summary(read(os.path.join(out, "x6_requests.partial.csv")), out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--smoke", action="store_true", help="tiny grid into results/x6_smoke")
    ap.add_argument("--analyze", action="store_true", help="summary from saved rows")
    a = ap.parse_args()
    if a.analyze:
        analyze(a.smoke)
    else:
        run(a.workers, a.smoke)
        analyze(a.smoke)
