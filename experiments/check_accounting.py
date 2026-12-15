"""Compare the two regret calculations for Table S1.

The submitted surrogate adds an exact drift term to a learning term computed
on gaps frozen at each block's start.  Here the same decisions are laid out
in time (queries per level in arm order, then the commitment) and the regret
of that action sequence is integrated exactly against the moving optimum.
Both totals come from the same run, so they differ only in the accounting.

    python experiments/check_accounting.py            # 120 trials per point, as Figure 2
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from qnsb import fig2  # noqa: E402
from qnsb import surrogate as S  # noqa: E402

OUT = os.path.join(ROOT, "results", "checks")


def _job(args):
    experiment, value, trial, mode = args
    out = fig2.run_point(experiment, value, trial, "", mode, timeline=True)
    return {"experiment": experiment, "value": value, "trial": trial, "mode": mode,
            "timeline": out["total"], "decomposition": out["decomposition_total"]}


def _slopes(rows, experiment, mode, key, values):
    sub = [r for r in rows if r["experiment"] == experiment and r["mode"] == mode]
    trials = sorted({r["trial"] for r in sub})
    look = {(r["trial"], r["value"]): r[key] for r in sub}
    a = np.array([[look[(t, float(v))] for v in values] for t in trials])
    per_trial = np.array([S.fit_slope(values, row)[0] for row in a])
    return (float(np.median(per_trial)), float(np.quantile(per_trial, 0.025)),
            float(np.quantile(per_trial, 0.975)), S.fit_slope(values, np.median(a, 0))[0])


def main(trials=120, workers=None):
    os.makedirs(OUT, exist_ok=True)
    jobs = [(e, float(v), t, m)
            for e, vals in (("budget", fig2.BUDGETS), ("arms", fig2.ARMS))
            for v in vals for t in range(trials) for m in ("quantum", "classical")]
    with ProcessPoolExecutor(max_workers=workers or max(1, (os.cpu_count() or 2) - 1)) as ex:
        rows = list(ex.map(_job, jobs, chunksize=16))
    with open(os.path.join(OUT, "accounting.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    lines = ["# Timeline vs decomposition accounting on the Figure 2 grid",
             f"({trials} trials per point; same runs, two accountings)", "",
             "| sweep | mode | median timeline/decomposition (min, max over points) |"
             " slope, decomposition | slope, timeline |",
             "|---|---|---|---|---|"]
    for e, vals in (("budget", fig2.BUDGETS), ("arms", fig2.ARMS)):
        for m in ("quantum", "classical"):
            ratios = []
            for v in vals:
                rr = [r["timeline"] / r["decomposition"] for r in rows
                      if r["experiment"] == e and r["mode"] == m and r["value"] == float(v)]
                ratios.append(np.median(rr))
            sd = _slopes(rows, e, m, "decomposition", vals)
            st = _slopes(rows, e, m, "timeline", vals)
            lines.append(
                f"| {e} | {m} | {np.median(ratios):.3f} ({min(ratios):.3f}, {max(ratios):.3f}) | "
                f"{sd[0]:.3f} [{sd[1]:.3f}, {sd[2]:.3f}] | {st[0]:.3f} [{st[1]:.3f}, {st[2]:.3f}] |")
    lines += ["", "Slopes: median per-trial log-log slope [2.5th, 97.5th percentile],"
              " as in Table S1."]
    text = "\n".join(lines) + "\n"
    with open(os.path.join(OUT, "accounting.md"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=120)
    ap.add_argument("--workers", type=int, default=None)
    main(**vars(ap.parse_args()))
