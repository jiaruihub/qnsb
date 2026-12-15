"""X3: amplitude estimation when the oracle drifts during the request (Lemma 2).

Study design (see docs/EXPERIMENTS.md, X3)

* Two-point rewards {1/2 - sigma, 1/2 + sigma} with sigma = 1/2; a request is
  planned for accuracy eps at confidence alpha = 0.01 by the reference planner
  (M a power of two, R odd votes):
      eps = 1/8 -> M = 64, R = 15;  1/16 -> 128, 15;  1/32 -> 256, 15.
* The mean path covers the whole request (every vote) with total variation D,
  from c - D/2 to c + D/2.  Deviation from the plan, recorded on 2026-12-06:
  the plan centred every path on c = 1/2, but p = 1/2 puts the phase exactly on
  the QPE grid for every M, which makes the stationary estimate exact and every
  small-drift failure probability artificially tiny (first run).  The centre c
  now ranges over 17 values in [0.3, 0.7]; results are reported per centre and
  as the worst case over centres and paths.  Means stay in [0.05, 0.95].
      ramp       linear in the round index;
      staircase  16 equal steps;
      jump@f     one jump after a fraction f in {1/8, 3/8, 5/8, 7/8} of the rounds.
* D / eps in {0, 2^-13, 2^-11, 2^-9, 2^-7, 2^-5, 2^-3, 2^-2, 2^-1, 1, 2, 4}.
* Oracles: the canonical (Givens) completion of Proposition 1 and the qubit
  (Ry) completion.
* Every law is exact (no sampling).  Reported for the median-of-R request and
  for a single vote (the base circuit):
      fail_lemma2  P(mu_hat outside [min_t mu_t - eps, max_t mu_t + eps]), i.e.
                   max_t |mu_hat - mu_t| > eps + D, the event Lemma 2 controls;
      fail_start   P(|mu_hat - mu_first round| > eps);
      fail_avg     P(|mu_hat - average mean| > eps);
      mae_avg      E|mu_hat - average mean|;
      tv_frozen    total variation distance to the law at the frozen average mean.

    python experiments/x3_drift_qae.py
"""

from __future__ import annotations

import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from qnsb import plotting as P  # noqa: E402
from qnsb import qae_drift as Q  # noqa: E402

OUT = os.path.join(ROOT, "results", "x3")
FIG = os.path.join(ROOT, "figures", "x3_drift_qae.pdf")
SIGMA = 0.5
ALPHA = 0.01
PLANS = ((1 / 8, 6, 15), (1 / 16, 7, 15), (1 / 32, 8, 15))   # (eps, m, R)
CENTERS = tuple(np.round(np.linspace(0.3, 0.7, 17), 4))
RATIOS = (0.0, 2 ** -13, 2 ** -11, 2 ** -9, 2 ** -7, 2 ** -5, 2 ** -3, 2 ** -2, 2 ** -1,
          1.0, 2.0, 4.0)
PATHS = ("ramp", "staircase", "jump@0.125", "jump@0.375", "jump@0.625", "jump@0.875")
COMPLETIONS = ("givens", "ry")


def path(kind, N, D, center):
    if kind == "ramp":
        return Q.ramp_path(N, center, D)
    if kind == "staircase":
        return Q.staircase_path(N, center, D)
    return Q.jump_path(N, center, D, float(kind.split("@")[1]))


def measures(law, f, M, mus, eps):
    mu_hat = Q.decode(f, M, SIGMA)
    lo, hi = mus.min() - eps, mus.max() + eps
    avg = mus.mean()
    return {
        "fail_lemma2": float(law[(mu_hat < lo - 1e-12) | (mu_hat > hi + 1e-12)].sum()),
        "fail_start": float(law[np.abs(mu_hat - mus[0]) > eps + 1e-12].sum()),
        "fail_avg": float(law[np.abs(mu_hat - avg) > eps + 1e-12].sum()),
        "mae_avg": float((law * np.abs(mu_hat - avg)).sum()),
    }


def _job(args):
    eps, m, R, completion, kind, center = args
    M = 2 ** m
    n = 2 * M - 1
    N = R * n
    rows = []
    for ratio in RATIOS:
        D = ratio * eps
        mus = path(kind, N, D, center)
        f, law, votes = Q.request_law(mus, SIGMA, m, R, completion)
        # frozen reference: stationary law at the request's average mean
        p_avg = float(Q.p_of_mu(mus.mean(), SIGMA))
        frozen1 = Q.fold(Q.textbook_law(p_avg, m))
        frozen = Q.median_law([frozen1] * R)
        row = {"eps": eps, "M": M, "R": R, "completion": completion, "path": kind,
               "center": center, "D_over_eps": ratio, "D": D}
        for k, v in measures(law, f, M, mus, eps).items():
            row[k] = v
        row["tv_frozen"] = 0.5 * float(np.abs(law - frozen).sum())
        # single vote: the first vote, judged against its own rounds
        for k, v in measures(votes[0], f, M, mus[:n], eps).items():
            row["vote1_" + k] = v
        rows.append(row)
    return rows


def run_all(workers=None):
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(eps, m, R, c, kind, center) for eps, m, R in PLANS for c in COMPLETIONS
            for kind in PATHS for center in CENTERS]
    jobs.sort(key=lambda j: -j[1])
    with ProcessPoolExecutor(max_workers=workers or max(1, (os.cpu_count() or 2) - 1)) as ex:
        rows = [r for rs in ex.map(_job, jobs) for r in rs]
    return rows


def write(rows):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "x3_drift_qae.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def summary(rows):
    lines = ["# X3: amplitude estimation under a drifting oracle", "",
             "Exact laws; sigma = 1/2; alpha = 0.01; R = 15 votes.  Worst case over the six "
             "drift paths (ramp, staircase, four jump offsets) and the 17 path centres in "
             "[0.3, 0.7] at each D/eps.", ""]
    for completion in COMPLETIONS:
        lines += [f"## {completion} completion", "",
                  "| eps (M) | D/eps | fail_lemma2 (request) | fail_start (request) | "
                  "fail_avg (request) | fail_lemma2 (one vote) | TV to frozen law |",
                  "|---|---|---|---|---|---|---|"]
        for eps, m, R in PLANS:
            for ratio in RATIOS:
                sub = [r for r in rows if r["eps"] == eps and r["completion"] == completion
                       and r["D_over_eps"] == ratio]
                w = lambda k: max(r[k] for r in sub)  # noqa: E731
                lines.append(f"| {eps:g} ({2 ** m}) | {ratio:g} | {w('fail_lemma2'):.2e} | "
                             f"{w('fail_start'):.2e} | {w('fail_avg'):.2e} | "
                             f"{w('vote1_fail_lemma2'):.2e} | {w('tv_frozen'):.3f} |")
        lines.append("")
    text = "\n".join(lines) + "\n"
    with open(os.path.join(OUT, "x3_summary.md"), "w") as f:
        f.write(text)
    return text


def figure(rows):
    P.style()
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(P.FULL_WIDTH, 2.35), sharey=True,
                             gridspec_kw={"wspace": 0.08})
    floor = 1e-12
    xr = np.array([r for r in RATIOS if r > 0])
    x0 = xr[0] / 4.0                      # where D = 0 is drawn
    colors = {1 / 8: P.BLUE_RAMP[0], 1 / 16: P.BLUE_RAMP[2], 1 / 32: P.BLUE_RAMP[3]}
    markers = {1 / 8: "o", 1 / 16: "s", 1 / 32: "^"}
    for ax, (key, title) in zip(axes, (("fail_lemma2",
                                        r"(a) $\mathrm{max}_t\,|\hat\mu-\mu_t|>\varepsilon+D$"),
                                      ("fail_start", r"(b) $|\hat\mu-\mu_{\mathrm{start}}|>\varepsilon$"))):
        for eps, m, R in PLANS:
            sub = [r for r in rows if r["eps"] == eps and r["completion"] == "givens"]
            ys = []
            for ratio in RATIOS:
                ys.append(max(r[key] for r in sub if r["D_over_eps"] == ratio))
            xs = np.array([x0] + list(xr))
            ax.plot(xs, np.maximum(ys, floor), color=colors[eps], marker=markers[eps],
                    ls="-", label=rf"$\varepsilon=1/{int(round(1 / eps))}$")
        ax.axhline(ALPHA, color=P.GRAY, lw=0.8, ls="--")
        ax.text(x0, ALPHA * 2.5, r"$\alpha$", va="bottom", ha="center", color=P.GRAY)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_ylim(floor / 3, 3)
        ticks = [x0, 2 ** -12, 2 ** -8, 2 ** -4, 1, 4]
        ax.set_xticks(ticks)
        ax.set_xticklabels(["0", r"$2^{-12}$", r"$2^{-8}$", r"$2^{-4}$", "1", "4"])
        ax.set_xlabel(r"drift during the request, $D/\varepsilon$")
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("failure probability (worst case)")
    axes[0].legend(loc="lower center", ncol=3, borderaxespad=0.3, handlelength=1.6,
                   columnspacing=1.0)
    return P.save(fig, FIG)


def read():
    with open(os.path.join(OUT, "x3_drift_qae.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            if k not in ("completion", "path"):
                r[k] = float(v)
    return rows


def main(workers=None, plot_only=False):
    if plot_only:
        rows = read()
    else:
        rows = run_all(workers)
        write(rows)
    print(summary(rows))
    print("figure:", figure(rows))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--plot-only", action="store_true",
                    help="redraw the summary and figure from the saved CSV")
    main(**vars(ap.parse_args()))
