"""
E2  ->  Figure 2  (signature figure): the coherence window is real.

Fix T and sweep the hard-restart period w for five variation budgets V_T.  Each
curve is U-shaped -- too-frequent restarts waste learning, too-rare restarts let
drift corrupt the estimate -- and the empirical minimizer w_hat(V_T) tracks the
coherence window  w* = sqrt((K+||sigma||_1) T / V_T): a slope of -1/2 in
log w_hat vs log V_T (inset), up to the O(1) constant hidden by the "asymp" sign.

The environment does not depend on the algorithm's block length, so each trial
builds ONE environment and is evaluated at every candidate w (parallel over trials).

Run:  python run_e2.py [--fast]
"""
import os, sys, argparse, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qnsb

HERE = os.path.dirname(os.path.abspath(__file__))
RES, FIG = os.path.join(HERE, "results"), os.path.join(HERE, "figures")
K = 10
SIGMA = np.full(K, 0.1)                 # ||sigma||_1 = 1 (clean coherence-window range)
S1 = float(SIGMA.sum())
QMASS = K + S1
T = 1e6
V_TS = np.array([1e2, 3.16e2, 1e3, 3.16e3, 1e4])
WS = np.unique(np.round(np.logspace(0.6, 4.0, 26)).astype(int)).astype(float)
SEED = 20260728


def _job(args):
    """One trial for a budget: regret at every candidate window on one env."""
    V_T, seed = args
    env = qnsb.make_random_walk(int(T), K, SIGMA, V_T, np.random.default_rng(seed))
    reg = np.empty(len(WS))
    for wi, w in enumerate(WS):
        reg[wi] = qnsb.simulate_restart(env, w, "quantum",
                                        np.random.default_rng(seed * 7 + wi))["total"]
    return reg


def main(fast=False):
    os.makedirs(RES, exist_ok=True); os.makedirs(FIG, exist_ok=True)
    qnsb.set_pub_style()
    nproc = 1 if fast else 4
    ntrial = 25 if fast else 80

    curves, what = {}, {}
    for V_T in V_TS:
        jobs = [(V_T, SEED + int(V_T) + j) for j in range(ntrial)]
        R = np.array(qnsb.pmap(_job, jobs, nproc=nproc))          # (ntrial, nW)
        curves[V_T] = (R.mean(axis=0), R.std(axis=0))             # mean, +/- 1 s.d.
        what[V_T] = WS[int(np.argmin(curves[V_T][0]))]
    vv = np.array(V_TS); wh = np.array([what[v] for v in V_TS])
    slope, intc, se = qnsb.fit_slope_se(vv, wh)
    print(f"[E2] w_hat: {wh.astype(int)}   w*: {np.round(np.sqrt(QMASS*T/vv)).astype(int)}")
    print(f"[E2] slope(log w_hat vs log V_T) = {slope:.3f} ± {se:.3f}  (predict -0.5)")

    with open(os.path.join(RES, "e2_regret_vs_w.csv"), "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["V_T", "w", "regret_mean", "regret_sd"])
        for V_T in V_TS:
            for wi, w in enumerate(WS):
                wr.writerow([V_T, w, curves[V_T][0][wi], curves[V_T][1][wi]])

    # ---------------- Figure 2 (two panels: U-curves + coherence-window fit) ----
    fig, (ax, axr) = plt.subplots(1, 2, figsize=(9.6, 4.2),
                                  gridspec_kw={"width_ratios": [2.4, 1]})
    cols = qnsb.CB_SEQ
    for c, V_T in zip(cols, V_TS):
        mean, half = curves[V_T]
        ax.plot(WS, mean, "o-", color=c, ms=4, label=rf"$V_T=10^{{{np.log10(V_T):.1f}}}$")
        ax.fill_between(WS, mean - half, mean + half, color=c, alpha=0.22, lw=0)
        ax.axvline(np.sqrt(QMASS * T / V_T), color=c, ls=":", lw=1.1, alpha=0.8)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"restart period $w$"); ax.set_ylabel(r"dynamic regret $R(T)$")
    ax.set_title(rf"(a) E2: regret vs restart period ($T=10^{{{int(np.log10(T))}}}$);"
                 "\n" r"dotted lines mark $w^\star=\sqrt{(K+\|\sigma\|_1)T/V_T}$")
    ax.legend(title=r"budget (shaded $\pm1$ s.d.)", loc="upper right",
              ncol=1, fontsize=8, title_fontsize=8)

    # right panel: empirical minimizer vs budget
    axr.loglog(vv, wh, "o", color="k", ms=7, label=r"empirical $\hat w$")
    vg = np.logspace(np.log10(vv.min()) - 0.15, np.log10(vv.max()) + 0.15, 50)
    axr.loglog(vg, wh[2] * (vg / vv[2]) ** (-0.5), "-", color=qnsb.CB["gray"], lw=1.6,
               label=r"slope $-1/2$")
    axr.set_xlabel(r"budget $V_T$"); axr.set_ylabel(r"minimizer $\hat w$")
    axr.set_title(rf"(b) $\hat w \propto V_T^{{{slope:.2f}\pm{se:.2f}}}$")
    axr.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"figure2_e2.{ext}"))
    print("[fig] wrote figures/figure2_e2.pdf/.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--fast", action="store_true")
    main(**vars(ap.parse_args()))
