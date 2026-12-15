"""X1: refinement diagnostics for the Figure 2 surrogate.

With more arms or faster drift, we expect fewer
refinement levels to fit in a block. We test whether this makes the
finite-horizon slopes steeper than the square-root prediction.

Runs (each on the budget sweep in Figure 2(a), K=8, and arm sweep in Figure S2, V_T=100):

  base     T=1e6, ladder ratio 2: the submitted runs, now with per-block
           diagnostics (bit-identical totals).
  sqrt2    T=1e6, ladder ratio sqrt(2), same floor: more levels fit.
  horizon  T in {1e7, 1e8, 1e9} at the same V_T and K values.
  fixedTV  T in {1e7, 1e8} with V_T scaled by T/1e6, so T/V_T and the
           window are those of the submitted runs (control).
  cost3    T=1e6, every estimate charged 3x (Lcost=3), same windows: fewer
           levels fit, a dose-response check of the hypothesis.  Blocks that
           run no level commit to a random arm (no free initial estimate).

The submitted runs never commit on the free initial estimate (zero_level is 0
in every base run), so a separate no-free-estimate rerun of base is not needed.

Supplement (``--runs horizon_delta``): the horizon runs with the synthetic
failure rate scaled as delta = 0.02 * 1e6 / T, so that the expected number of
failed estimates over the horizon stays as at T = 1e6.  With delta fixed at
0.02, failed estimates add regret that grows with T but hardly with V_T or K.

    python experiments/x1_refinement.py            # 120 trials per point
    python experiments/x1_refinement.py --trials 16 --out x1_quick.csv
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
from qnsb import fig2  # noqa: E402
from qnsb import surrogate as S  # noqa: E402

OUT = os.path.join(ROOT, "results", "x1")

FIELDS = [
    "run", "experiment", "value", "trial", "mode", "T", "K", "V", "w", "ratio", "Lcost", "delta",
    "total", "learning", "drift", "query", "commit",
    "levels_mean", "levels_min", "levels_max", "frac_single", "frac_floor",
    "frac_budget", "final_eps_mean", "floor", "commit_share", "n_active_commit",
    "wrong_commit", "zero_level", "realized_V_T", "amplitude",
]


def _summarise(run, out, ratio, lcost, delta):
    d = out["diag"]
    scale = d["block_len"] / out["w"]
    levels = d["levels"]
    ran = levels > 0
    nb = len(levels)
    return {
        "run": run, "experiment": out["experiment"], "value": out["value"],
        "trial": out["trial"], "mode": out["mode"], "T": out["T"], "K": out["K"],
        "V": out["target_V_T"], "w": out["w"], "ratio": ratio, "Lcost": lcost, "delta": delta,
        "total": out["total"], "learning": out["learning"], "drift": out["drift"],
        "query": float((d["query_regret"] * scale).sum()),
        "commit": float((d["commit_regret"] * scale).sum()),
        "levels_mean": float(levels.mean()), "levels_min": int(levels.min()),
        "levels_max": int(levels.max()),
        "frac_single": float(np.mean(d["reason"] == S.STOP_SINGLE)),
        "frac_floor": float(np.mean(d["reason"] == S.STOP_FLOOR)),
        "frac_budget": float(np.mean(d["reason"] == S.STOP_BUDGET)),
        "final_eps_mean": float(np.nanmean(d["final_eps"])) if ran.any() else float("nan"),
        "floor": float(d["floor"]),
        "commit_share": float(np.minimum(d["commit_rounds"], d["block_len"]).sum()
                              / d["block_len"].sum()),
        "n_active_commit": float(d["n_active"].mean()),
        "wrong_commit": float(np.mean(d["committed_gap"] > 0)),
        "zero_level": float(np.mean(~ran)) if nb else 0.0,
        "realized_V_T": out["realized_V_T"],
        "amplitude": 0.15 + 0.20 * out["gap_scale"],
    }


def _job(args):
    run, experiment, value, trial, mode, T, ratio, vscale, free, lcost, delta = args
    kw = {"diagnostics": True, "ratio": ratio, "Lcost": lcost}
    if delta != 0.02:
        kw["delta"] = delta
    if not free:
        kw["free_initial_estimate"] = False
    if vscale != 1.0:
        # fixed T/V_T control: scale the budget with the horizon
        K, V, _ = fig2.point_parameters(experiment, value)
        out = _run_scaled(experiment, value, trial, mode, T, V * vscale, kw)
    else:
        out = fig2.run_point(experiment, value, trial, "", mode, T=T, **kw)
    return _summarise(run, out, ratio, lcost, delta)


def _run_scaled(experiment, value, trial, mode, T, V, kw):
    """Like fig2.run_point but with an explicit budget (same seeds, same K)."""
    K, _, _ = fig2.point_parameters(experiment, value)
    sigma = np.full(K, fig2.SIGMA)
    seed, est_seed, gap_scale = fig2.seeds(experiment, value, trial)
    env = S.make_drift_uniform(int(T), K, sigma, V, np.random.default_rng(seed),
                               A_amp=0.15 + 0.20 * gap_scale)
    wstar = S.oracle_window(sigma, T, V, mode)
    w = float(np.clip(fig2.default_window_scale(mode) * wstar, 1.0, T))
    if "free_initial_estimate" in kw:
        kw = dict(kw, commit_rng=np.random.default_rng(est_seed + 77))
    kw = dict(kw)
    delta = kw.pop("delta", 0.02)
    out = S.simulate_restart(env, w, mode, np.random.default_rng(est_seed), delta=delta, **kw)
    out.update({"experiment": experiment, "value": float(value), "trial": trial,
                "mode": mode, "T": float(T), "K": K, "target_V_T": float(V),
                "realized_V_T": env.V_T, "w": w, "gap_scale": gap_scale})
    return out


RUNS = [
    ("base", 1e6, 2.0, 1.0, True, 1.0, 0.02),
    ("sqrt2", 1e6, float(np.sqrt(2.0)), 1.0, True, 1.0, 0.02),
    ("cost3", 1e6, 2.0, 1.0, False, 3.0, 0.02),
    ("horizon", 1e7, 2.0, 1.0, True, 1.0, 0.02),
    ("horizon", 1e8, 2.0, 1.0, True, 1.0, 0.02),
    ("horizon", 1e9, 2.0, 1.0, True, 1.0, 0.02),
    ("fixedTV", 1e7, 2.0, 10.0, True, 1.0, 0.02),
    ("fixedTV", 1e8, 2.0, 100.0, True, 1.0, 0.02),
    ("horizon_delta", 1e7, 2.0, 1.0, True, 1.0, 0.002),
    ("horizon_delta", 1e8, 2.0, 1.0, True, 1.0, 0.0002),
    ("horizon_delta", 1e9, 2.0, 1.0, True, 1.0, 0.00002),
]
MAIN_RUNS = ("base", "sqrt2", "cost3", "horizon", "fixedTV")


def build_jobs(ntrial, runs=MAIN_RUNS):
    jobs = []
    for run, T, ratio, vscale, free, lcost, delta in [r for r in RUNS if r[0] in runs]:
        # the 1e9 horizon is the slowest; 40 trials are enough for its slopes
        nt = min(ntrial, 40) if T >= 1e9 else ntrial
        for trial in range(nt):
            for experiment, values in (("budget", fig2.BUDGETS), ("arms", fig2.ARMS)):
                for value in values:
                    for mode in ("quantum", "classical"):
                        jobs.append((run, experiment, float(value), trial, mode, T,
                                     ratio, vscale, free, lcost, delta))
    # big jobs first for better load balance
    jobs.sort(key=lambda j: -j[5] * (j[2] if j[1] == "arms" else 8))
    return jobs


def main(trials=120, workers=None, runs=",".join(MAIN_RUNS), out="x1_runs.csv"):
    os.makedirs(OUT, exist_ok=True)
    jobs = build_jobs(trials, tuple(runs.split(",")))
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    t0 = time.time()
    print(f"[x1] {len(jobs)} runs on {workers} workers")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_job, jobs, chunksize=8))
    rows.sort(key=lambda r: (r["run"], r["T"], r["experiment"], r["mode"], r["value"], r["trial"]))
    path = os.path.join(OUT, out)
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        wr.writeheader()
        wr.writerows(rows)
    print(f"[x1] wrote {path} ({len(rows)} rows) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=120)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--runs", default=",".join(MAIN_RUNS),
                    help="comma-separated run names (add horizon_delta for the supplement)")
    ap.add_argument("--out", default="x1_runs.csv")
    main(**vars(ap.parse_args()))
