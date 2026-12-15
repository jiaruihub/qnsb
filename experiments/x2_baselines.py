"""X2: tuned classical baselines under matched budgets.

Protocol fixed before testing (see docs/EXPERIMENTS.md, X2)

* Grid: Figure 2's sweeps at T = 1e6 (V_T at K = 8; K at V_T = 100) on the
  same leader-swap family and amplitude law.
* Methods, each with one tuned parameter (its window):
    quantum_c{c}   the Figure 2 surrogate under quantum pricing, every estimate
                   charged c times (Lcost = c), c in {1, 2, 4, ..., 128};
    classical_sur  the Figure 2 matched classical surrogate (Lcost = 1);
    se_restart, sw_ucb, d_ucb, rexp3   on actual rewards (qnsb.baselines).
* Window grid: {2^j : j = -3..10} times each method's nominal scale, plus T;
  rounded, clipped to [1, T], deduplicated.
* Selection: 20 development paths per grid point (seed root 2026102901); the
  lowest mean dynamic regret wins, ties go to the smaller window.  Choices are
  written to x2_selected.csv before any test path is drawn.
* Test: 120 fresh paths per grid point (seed root 2026102902).  All methods see
  the same means and the same reward draws.  Each method runs at its selected
  and at its nominal window; quantum_c1 also at Figure 2's 2 w*.
* Regret: the exact moving-optimum regret of the realised actions, for every
  method (the surrogates use simulate_restart_timeline).

Second family (``--family switch``, added on 2026-12-06 after a one-path look
at the first family showed full-history UCB tracking its two antiphase arms;
fixed before any switch-family run): the switching-leader construction behind
the classical lower bound (``surrogate.make_switching``), every arm at 1/2 and
one leader at 1/2 + gap, with gap = (K sigma^2 V_T / T)^(1/3) and segments of
gap T / V_T rounds.  Same grid, methods, windows, selection and test protocol;
its paths use separate seeds.

    python experiments/x2_baselines.py                 # full protocol
    python experiments/x2_baselines.py --ndev 2 --ntest 2 --quick
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from qnsb import baselines as BL  # noqa: E402
from qnsb import fig2  # noqa: E402
from qnsb import surrogate as S  # noqa: E402

OUT = os.path.join(ROOT, "results", "x2")
T = int(fig2.T_SUBMITTED)
ROOT_DEV, ROOT_TEST = 2026102901, 2026102902
EXP_ID = {"budget": 1, "arms": 2}
FAMILY_ID = {"leaderswap": 0, "switch": 1}
FAMILY = "leaderswap"
MULTS = tuple(2.0 ** j for j in range(-3, 11))
QCOSTS = (1, 2, 4, 8, 16, 32, 64, 128)
METHODS = tuple(f"quantum_c{c}" for c in QCOSTS) + ("classical_sur",) + BL.METHODS


def points(quick=False):
    pts = [("budget", float(v)) for v in fig2.BUDGETS] + [("arms", float(k)) for k in fig2.ARMS]
    if quick:
        pts = [("budget", 30.0), ("budget", 4000.0), ("arms", 4.0), ("arms", 512.0)]
    return pts


def path_seeds(root, experiment, value, p, family=None):
    family = family or FAMILY
    key = (EXP_ID[experiment], int(round(value * 100)), p)
    if FAMILY_ID[family]:
        key = (FAMILY_ID[family],) + key
    ss = np.random.SeedSequence(root, spawn_key=key)
    return [int(x) for x in ss.generate_state(6, dtype=np.uint64)]


def make_path(root, experiment, value, p, family=None):
    """(env, seeds): seeds = env, reward, policy, surrogate, commit, amplitude."""
    family = family or FAMILY
    K, V, _ = fig2.point_parameters(experiment, value)
    seeds = path_seeds(root, experiment, value, p, family)
    sigma = np.full(K, fig2.SIGMA)
    if family == "switch":
        env = S.make_switching(T, K, sigma, V, np.random.default_rng(seeds[0]))
    else:
        g = float(np.random.default_rng(seeds[5]).uniform(0.35, 1.0))
        env = S.make_drift_uniform(T, K, sigma, V, np.random.default_rng(seeds[0]),
                                   A_amp=0.15 + 0.20 * g)
    return env, seeds


def nominal(method, K, V):
    sigma = np.full(K, fig2.SIGMA)
    if method.startswith("quantum"):
        return S.oracle_window(sigma, T, V, "quantum")
    if method == "classical_sur":
        return S.oracle_window(sigma, T, V, "classical")
    return BL.nominal_scale(method, K, sigma, T, V)


def window_grid(nom):
    out, seen = [], set()
    for m in MULTS:
        w = int(min(max(round(m * nom), 1), T))
        if w not in seen:
            out.append((m, w))
            seen.add(w)
    if T not in seen:
        out.append((T / nom, T))
    return out


def run(method, env, w, seeds):
    if method.startswith("quantum") or method == "classical_sur":
        mode = "classical" if method == "classical_sur" else "quantum"
        c = 1.0 if mode == "classical" else float(method.split("_c")[1])
        out = S.simulate_restart_timeline(
            env, float(w), mode, np.random.default_rng(seeds[3]), delta=0.02, Lcost=c,
            free_initial_estimate=False, commit_rng=np.random.default_rng(seeds[4]))
        return out["total"]
    return float(BL.run_method(method, env, w, seeds[1], seeds[2]))


def _dev_job(args):
    experiment, value, p, family = args
    env, seeds = make_path(ROOT_DEV, experiment, value, p, family)
    K, V, _ = fig2.point_parameters(experiment, value)
    rows = []
    for method in METHODS:
        nom = nominal(method, K, V)
        for mult, w in window_grid(nom):
            t0 = time.time()
            reg = run(method, env, w, seeds)
            rows.append({"phase": "dev", "experiment": experiment, "value": value, "path": p,
                         "method": method, "setting": "grid", "mult": mult, "window": w,
                         "nominal": nom, "regret": reg, "seconds": time.time() - t0})
    return rows


def _test_job(args):
    experiment, value, p, chosen, family = args
    env, seeds = make_path(ROOT_TEST, experiment, value, p, family)
    K, V, _ = fig2.point_parameters(experiment, value)
    rows = []
    for method in METHODS:
        nom = nominal(method, K, V)
        settings = [("tuned",) + chosen[method], ("nominal", 1.0, int(min(max(round(nom), 1), T)))]
        if method == "quantum_c1":
            settings.append(("fig2", 2.0, int(min(max(round(2 * nom), 1), T))))
        done = {}
        for name, mult, w in settings:
            t0 = time.time()
            if w not in done:
                done[w] = run(method, env, w, seeds)
            rows.append({"phase": "test", "experiment": experiment, "value": value, "path": p,
                         "method": method, "setting": name, "mult": mult, "window": w,
                         "nominal": nom, "regret": done[w], "seconds": time.time() - t0})
    return rows


def _write(path, rows):
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def select(dev_rows):
    """Lowest mean dev regret per (point, method); ties to the smaller window."""
    acc = {}
    for r in dev_rows:
        key = (r["experiment"], r["value"], r["method"], r["mult"], r["window"])
        acc.setdefault(key, []).append(r["regret"])
    best = {}
    for (e, v, m, mult, w), regs in acc.items():
        score = (float(np.mean(regs)), w)
        k = (e, v, m)
        if k not in best or score < best[k][0]:
            best[k] = (score, mult, w, len(regs))
    return best


def _order(jobs):
    # heavy points (many arms) first
    return sorted(jobs, key=lambda j: -(j[1] if j[0] == "arms" else 8.0))


def main(ndev=20, ntest=120, workers=None, quick=False, phase="all", family="leaderswap"):
    os.makedirs(OUT, exist_ok=True)
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    pts = points(quick)
    tag = ("" if family == "leaderswap" else f"_{family}") + ("_quick" if quick else "")
    sel_path = os.path.join(OUT, f"x2_selected{tag}.csv")
    if phase in ("all", "dev"):
        t0 = time.time()
        jobs = _order([(e, v, p, family) for e, v in pts for p in range(ndev)])
        print(f"[x2] dev: {len(jobs)} path jobs on {workers} workers", flush=True)
        with ProcessPoolExecutor(max_workers=workers) as ex:
            dev = [r for rows in ex.map(_dev_job, jobs) for r in rows]
        _write(os.path.join(OUT, f"x2_dev{tag}.csv"), dev)
        best = select(dev)
        sel = [{"experiment": e, "value": v, "method": m, "mult": mult, "window": w,
                "dev_mean": score[0], "ndev": n}
               for (e, v, m), (score, mult, w, n) in sorted(best.items())]
        _write(sel_path, sel)
        print(f"[x2] dev done in {time.time() - t0:.0f}s; selections in {sel_path}", flush=True)
    if phase in ("all", "test"):
        t0 = time.time()
        with open(sel_path, newline="") as f:
            sel = list(csv.DictReader(f))
        chosen = {}
        for r in sel:
            chosen.setdefault((r["experiment"], float(r["value"])), {})[r["method"]] = (
                float(r["mult"]), int(r["window"]))
        jobs = _order([(e, v, p, chosen[(e, v)], family) for e, v in pts for p in range(ntest)])
        print(f"[x2] test: {len(jobs)} path jobs on {workers} workers", flush=True)
        with ProcessPoolExecutor(max_workers=workers) as ex:
            test = [r for rows in ex.map(_test_job, jobs) for r in rows]
        _write(os.path.join(OUT, f"x2_test{tag}.csv"), test)
        print(f"[x2] test done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ndev", type=int, default=20)
    ap.add_argument("--ntest", type=int, default=120)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--phase", choices=("all", "dev", "test"), default="all")
    ap.add_argument("--family", choices=tuple(FAMILY_ID), default="leaderswap")
    main(**vars(ap.parse_args()))
