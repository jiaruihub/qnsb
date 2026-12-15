"""X2, horizon sweep: tuned baselines on the lower-bound family as T grows.

Question.  On the switching-leader instances behind the classical lower bound,
does the restart learner's regret fall relative to uniform random play as the
horizon grows, as the rates predict, while every tuned classical method stays
at a constant fraction of it?  Theory: on this family the classical regret is
Theta((K V_T)^(1/3) T^(2/3)), the same order as random play (gap * T), while
the quantum restart learner's is O~(sqrt(K V_T T)).

Protocol, fixed on 2026-12-06 before any run at T > 1e6 (it is X2's switching
protocol with T as a fourth coordinate):

* Family: ``surrogate.make_switching`` (every arm at 1/2, one leader at
  1/2 + gap, gap = (K sigma^2 V_T / T)^(1/3), the lead passing to a uniformly
  random other arm every gap * T / V_T rounds), sigma = 1/4.
* Grid: T in {1e6, 1e7, 1e8, 1e9} x (V_T, K) in {(30, 8), (250, 8)}.
* Methods and windows: as in X2.  quantum_c{c} is the Figure 2 surrogate with
  every estimate charged c times, c in {1, 2, 4, ..., 1024} (for the break-even
  cost c*); classical_sur, se_restart, sw_ucb, d_ucb and rexp3 as in X2.  Window
  grid {2^j : j = -3..10} times each method's nominal scale at that T, plus T.
  delta = 0.02 for both surrogates at every T (their charge has no log(1/delta)
  factor, so a smaller delta would be free for them; X2 used 0.02).
* Selection on 20 development paths (seed root 2026120601), lowest mean regret,
  ties to the smaller window; written before any test path is drawn.
* Test: 60 fresh paths per (T, V_T, K) (seed root 2026120602); every method at
  its selected and at its nominal window; uniform random play's exact regret
  is recorded per path as the normaliser.
* Regret: the exact moving-optimum regret of the realised actions (the
  surrogates use simulate_restart_timeline; the others play every round).

Cost: about 27 core-hours on Apple M4 Pro cores, almost all of it the four
classical methods at T = 1e9 (each plays 1e9 rounds per run, 23-47 s).  Run it
on a cluster (alpine/).

    python experiments/x2_horizon.py --smoke              # seconds, local check
    python experiments/x2_horizon.py --workers 64         # full protocol

Rows are appended to results/x2h/*.partial.csv as jobs finish, one write per
job; rerunning the same command skips complete jobs, so a run cut off by a
wall-time limit resumes where it stopped (qnsb/rowlog.py).
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from qnsb import baselines as BL  # noqa: E402
from qnsb import fig2  # noqa: E402
from qnsb import rowlog as RL  # noqa: E402
from qnsb import surrogate as S  # noqa: E402

# QNSB_RESULTS redirects outputs (e.g. to /scratch/alpine/$USER on a cluster)
OUT = os.path.join(os.environ.get("QNSB_RESULTS", os.path.join(ROOT, "results")), "x2h")
HORIZONS = (10 ** 6, 10 ** 7, 10 ** 8, 10 ** 9)
POINTS = ((30.0, 8), (250.0, 8))                  # (V_T, K)
ROOT_DEV, ROOT_TEST = 2026120601, 2026120602
MULTS = tuple(2.0 ** j for j in range(-3, 11))
QCOSTS = tuple(2 ** j for j in range(11))          # 1 .. 1024
METHODS = tuple(f"quantum_c{c}" for c in QCOSTS) + ("classical_sur",) + BL.METHODS
SIGMA = fig2.SIGMA
DELTA = 0.02


def path_seeds(root, T, V, K, p):
    key = (int(round(np.log10(T))), int(round(V * 100)), int(K), int(p))
    ss = np.random.SeedSequence(root, spawn_key=key)
    return [int(x) for x in ss.generate_state(6, dtype=np.uint64)]


def make_path(root, T, V, K, p):
    """(env, seeds): seeds = env, reward, policy, surrogate, commit, spare."""
    seeds = path_seeds(root, T, V, K, p)
    env = S.make_switching(int(T), K, np.full(K, SIGMA), V, np.random.default_rng(seeds[0]))
    return env, seeds


def nominal(method, T, V, K):
    sigma = np.full(K, SIGMA)
    if method.startswith("quantum"):
        return S.oracle_window(sigma, T, V, "quantum")
    if method == "classical_sur":
        return S.oracle_window(sigma, T, V, "classical")
    return BL.nominal_scale(method, K, sigma, T, V)


def window_grid(nom, T):
    out, seen = [], set()
    for m in MULTS:
        w = int(min(max(round(m * nom), 1), T))
        if w not in seen:
            out.append((m, w))
            seen.add(w)
    if T not in seen:
        out.append((T / nom, int(T)))
    return out


def run(method, env, w, seeds):
    if method.startswith("quantum") or method == "classical_sur":
        mode = "classical" if method == "classical_sur" else "quantum"
        c = 1.0 if mode == "classical" else float(method.split("_c")[1])
        out = S.simulate_restart_timeline(
            env, float(w), mode, np.random.default_rng(seeds[3]), delta=DELTA, Lcost=c,
            free_initial_estimate=False, commit_rng=np.random.default_rng(seeds[4]))
        return out["total"]
    return float(BL.run_method(method, env, w, seeds[1], seeds[2]))


def uniform_regret(env):
    """Exact regret of uniform random play: the mean over arms of always-k."""
    T = env.T
    regs = env.play_regret(np.arange(env.K), np.zeros(env.K), np.full(env.K, T))
    return float(np.mean(regs))


def _dev_job(args):
    T, V, K, p = args
    env, seeds = make_path(ROOT_DEV, T, V, K, p)
    rows = []
    for method in METHODS:
        nom = nominal(method, T, V, K)
        for mult, w in window_grid(nom, T):
            t0 = time.time()
            reg = run(method, env, w, seeds)
            rows.append({"phase": "dev", "T": T, "V": V, "K": K, "path": p, "method": method,
                         "setting": "grid", "mult": mult, "window": w, "nominal": nom,
                         "regret": reg, "seconds": round(time.time() - t0, 4)})
    return rows


def _test_job(args):
    T, V, K, p, chosen = args
    env, seeds = make_path(ROOT_TEST, T, V, K, p)
    rows = [{"phase": "test", "T": T, "V": V, "K": K, "path": p, "method": "uniform",
             "setting": "exact", "mult": "", "window": "", "nominal": "",
             "regret": uniform_regret(env), "seconds": 0.0}]
    for method in METHODS:
        nom = nominal(method, T, V, K)
        settings = [("tuned",) + chosen[method],
                    ("nominal", 1.0, int(min(max(round(nom), 1), T)))]
        done = {}
        for name, mult, w in settings:
            t0 = time.time()
            if w not in done:
                done[w] = run(method, env, w, seeds)
            rows.append({"phase": "test", "T": T, "V": V, "K": K, "path": p, "method": method,
                         "setting": name, "mult": mult, "window": w, "nominal": nom,
                         "regret": done[w], "seconds": round(time.time() - t0, 4)})
    return rows


FIELDS = ("phase", "T", "V", "K", "path", "method", "setting", "mult", "window", "nominal",
          "regret", "seconds")


ID_FIELDS = ("phase", "T", "V", "K", "path", "method", "setting", "mult", "window")


def _read(path):
    """Parsed rows of a result CSV.  Rows cut off by a killed run are skipped
    and rows written twice are kept once (qnsb.rowlog)."""
    raw, skipped, repeated = RL.read_rows(path, ID_FIELDS)
    rows = []
    for r in raw:
        try:
            r["T"] = int(float(r["T"]))
            r["V"] = float(r["V"])
            r["K"] = int(float(r["K"]))
            r["path"] = int(float(r["path"]))
            r["regret"] = float(r["regret"])
            for k in ("mult", "window", "nominal"):
                if r[k] != "":
                    r[k] = float(r[k])
        except ValueError:
            skipped += 1
            continue
        rows.append(r)
    if skipped or repeated:
        print(f"[x2h] {os.path.basename(path)}: ignored {skipped} unreadable and "
              f"{repeated} repeated rows", flush=True)
    return rows


def _job_key(r):
    return (int(r["T"]), float(r["V"]), int(r["K"]), int(r["path"]))


def _expected_rows(label, T, V, K):
    """Rows a finished job writes: every window of every method (dev), or
    random play plus each method's tuned and nominal settings (test)."""
    if label == "test":
        return 1 + 2 * len(METHODS)
    return sum(len(window_grid(nominal(m, T, V, K), T)) for m in METHODS)


def _complete(rows, label):
    """Keys of the jobs whose rows are all present."""
    n = Counter(_job_key(r) for r in rows)
    return {k for k, c in n.items() if c >= _expected_rows(label, *k[:3])}


def _run_phase(fn, jobs, partial, workers, label):
    """Run ``jobs`` (tuples whose first four entries are T, V, K, path),
    appending each job's rows to ``partial`` in one write as it finishes;
    skip jobs whose rows are all there already.  Returns the rows of the
    finished jobs."""
    cut = RL.repair_tail(partial)
    if cut:
        print(f"[x2h] {label}: removed a partial last line ({cut} bytes)", flush=True)
    done = _complete(_read(partial), label)
    todo = [j for j in jobs if tuple(j[:4]) not in done]
    print(f"[x2h] {label}: {len(jobs)} jobs, {len(jobs) - len(todo)} already done, "
          f"{len(todo)} to run on {workers} workers", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fn, j): j for j in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            RL.append_rows(partial, FIELDS, fut.result())
            j = futs[fut]
            print(f"[x2h] {label} {i}/{len(todo)} T={j[0]:.0e} V={j[1]:g} K={j[2]} "
                  f"path={j[3]} ({time.time() - t0:.0f}s)", flush=True)
    rows = _read(partial)
    done = _complete(rows, label)
    return [r for r in rows if _job_key(r) in done]


def select(dev_rows):
    """Lowest mean development regret per (T, V, K, method); ties to the
    smaller window."""
    acc = {}
    for r in dev_rows:
        key = (r["T"], r["V"], r["K"], r["method"], r["mult"], int(r["window"]))
        acc.setdefault(key, []).append(r["regret"])
    best = {}
    for (T, V, K, m, mult, w), regs in acc.items():
        score = (float(np.mean(regs)), w)
        k = (T, V, K, m)
        if k not in best or score < best[k][0]:
            best[k] = (score, mult, w, len(regs))
    return best


def _order(jobs):
    # longest jobs first: large T, then many arms
    return sorted(jobs, key=lambda j: (-j[0], -j[2], j[1], j[3]))


def main(ndev=20, ntest=60, workers=None, horizons=HORIZONS, phase="all", smoke=False):
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    out = OUT + ("_smoke" if smoke else "")
    os.makedirs(out, exist_ok=True)
    grid = [(T, V, K) for T in horizons for V, K in POINTS]
    sel_path = os.path.join(out, "x2h_selected.csv")
    if phase in ("all", "dev"):
        jobs = _order([(T, V, K, p) for T, V, K in grid for p in range(ndev)])
        dev = _run_phase(_dev_job, jobs, os.path.join(out, "x2h_dev.partial.csv"), workers, "dev")
        dev = [r for r in dev if (r["T"], r["V"], r["K"]) in set(grid) and r["path"] < ndev]
        missing = {(T, V, K, p) for T, V, K, p in jobs} - {_job_key(r) for r in dev}
        if missing:
            raise SystemExit(f"[x2h] {len(missing)} development jobs missing; rerun to finish")
        best = select(dev)
        sel = [{"T": T, "V": V, "K": K, "method": m, "mult": mult, "window": w,
                "dev_mean": score[0], "ndev": n}
               for (T, V, K, m), (score, mult, w, n) in sorted(best.items())]
        with open(sel_path, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(sel[0]))
            wr.writeheader()
            wr.writerows(sel)
        print(f"[x2h] selections written to {sel_path}", flush=True)
    if phase in ("all", "test"):
        with open(sel_path, newline="") as f:
            sel = list(csv.DictReader(f))
        chosen = {}
        for r in sel:
            key = (int(float(r["T"])), float(r["V"]), int(float(r["K"])))
            chosen.setdefault(key, {})[r["method"]] = (float(r["mult"]), int(float(r["window"])))
        jobs = _order([(T, V, K, p, chosen[(T, V, K)]) for T, V, K in grid
                       for p in range(ntest)])
        _run_phase(_test_job, jobs, os.path.join(out, "x2h_test.partial.csv"), workers, "test")
    print("[x2h] done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ndev", type=int, default=20)
    ap.add_argument("--ntest", type=int, default=60)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--horizons", type=lambda s: tuple(int(float(x)) for x in s.split(",")),
                    default=HORIZONS, help="comma-separated, e.g. 1e6,1e7")
    ap.add_argument("--phase", choices=("all", "dev", "test"), default="all")
    ap.add_argument("--smoke", action="store_true",
                    help="T in {1e6, 1e7}, 2 dev and 2 test paths, into results/x2h_smoke")
    a = ap.parse_args()
    if a.smoke:
        main(ndev=2, ntest=2, workers=a.workers, horizons=(10 ** 6, 10 ** 7), smoke=True)
    else:
        main(a.ndev, a.ntest, a.workers, a.horizons, a.phase)
