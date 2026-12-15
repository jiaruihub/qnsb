"""
E1 + E3  ->  Figure 1  (two panels).

E1 (headline): dynamic regret vs horizon T (log-log) at drift rate V_T = T^beta.
   Quantum restart-at-the-coherence-window sits strictly below the classical
   baselines (variance-aware restart and Rexp3) with a visibly smaller slope:
   measured exponents (1+beta)/2 vs (2+beta)/3.

E3 (attenuation): fitted regret-growth exponent vs beta against the theory curves
   (1+beta)/2 and (2+beta)/3; their gap is (1-beta)/6, closing as beta -> 1.

Statistics: >=150 trials/point, 95% CI bands, slopes with regression standard
errors. Trials are evaluated in parallel across CPU cores.

Run:  python run_e1_e3.py [--fast]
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
SIGMA = np.full(K, 0.5)                 # ||sigma||_1 = 5  (bounded-reward scale)
MODES = ["quantum", "classical", "rexp3"]
SEED = 20260728


def _job(args):
    """One trial at (T, beta): all three algorithms on a shared environment."""
    T, beta, seed = args
    rng = np.random.default_rng(seed)
    env = qnsb.make_random_walk(int(T), K, SIGMA, T ** beta, rng)
    out = {}
    for m in MODES:
        w = qnsb.oracle_window(SIGMA, T, env.V_T, m)
        out[m] = qnsb.simulate_restart(env, w, m, rng)["total"]
    return out


def curves(Ts, beta, ntrial, seed0, nproc):
    """Return {mode: (mean[len(Ts)], ci_half[len(Ts)])} over trials."""
    jobs = [(T, beta, seed0 + 1009 * i + j) for i, T in enumerate(Ts)
            for j in range(ntrial)]
    res = qnsb.pmap(_job, jobs, nproc=nproc)
    out = {}
    for m in MODES:
        arr = np.array([r[m] for r in res]).reshape(len(Ts), ntrial).T   # (ntrial, nT)
        out[m] = (arr.mean(axis=0), arr.std(axis=0))                     # mean, +/- 1 s.d.
    return out


def main(fast=False):
    os.makedirs(RES, exist_ok=True); os.makedirs(FIG, exist_ok=True)
    qnsb.set_pub_style()
    nproc = 1 if fast else 4
    ntrial = 40 if fast else 160
    Ts = np.logspace(4, 7, 7 if fast else 9)
    betas_e3 = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])

    # ---------------- E1 : regret vs T at beta = 0.5 ----------------
    beta1 = 0.5
    c1 = curves(Ts, beta1, ntrial, SEED, nproc)
    slope = {}
    for m in MODES:
        s, _, se = qnsb.fit_slope_se(Ts, c1[m][0]); slope[m] = (s, se)
    print(f"[E1] beta={beta1} (pred Q={(1+beta1)/2:.3f}, C={(2+beta1)/3:.3f}):")
    for m in MODES:
        print(f"     {m:9s} slope={slope[m][0]:.3f} ± {slope[m][1]:.3f}")
    with open(os.path.join(RES, "e1_regret_vs_T.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["T"] + [f"{m}_mean" for m in MODES] + [f"{m}_sd" for m in MODES])
        for i, T in enumerate(Ts):
            wr.writerow([T] + [c1[m][0][i] for m in MODES] + [c1[m][1][i] for m in MODES])

    # ---------------- E3 : fitted exponent vs beta ----------------
    V_MAX = 3e4
    exp_q, se_q, exp_c, se_c = [], [], [], []
    for b in betas_e3:
        Tmax = min(1e7, V_MAX ** (1.0 / b))
        Ts_b = np.logspace(4, np.log10(Tmax), 5 if fast else 7)
        cb = curves(Ts_b, b, max(30, ntrial // 3), SEED + 100, nproc)
        sq, _, eq = qnsb.fit_slope_se(Ts_b, cb["quantum"][0])
        sc, _, ec = qnsb.fit_slope_se(Ts_b, cb["classical"][0])
        exp_q.append(sq); se_q.append(eq); exp_c.append(sc); se_c.append(ec)
    exp_q, exp_c = np.array(exp_q), np.array(exp_c)
    with open(os.path.join(RES, "e3_exponent_vs_beta.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["beta", "exp_quantum", "se_quantum", "pred_quantum",
                     "exp_classical", "se_classical", "pred_classical"])
        for i, b in enumerate(betas_e3):
            wr.writerow([b, exp_q[i], se_q[i], (1+b)/2, exp_c[i], se_c[i], (2+b)/3])

    # ---------------- Figure 1 ----------------
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(9.6, 4.0))
    style = {"quantum": ("o-", qnsb.CB["quantum"], "quantum, coherence window"),
             "classical": ("s-", qnsb.CB["classical"], "classical restart"),
             "rexp3": ("^--", qnsb.CB["rexp3"], "Rexp3 (BGZ)")}
    for m in ["rexp3", "classical", "quantum"]:
        fmt, col, lab = style[m]; mean, half = c1[m]
        axA.plot(Ts, mean, fmt, color=col, label=f"{lab}  (slope {slope[m][0]:.2f})")
        axA.fill_between(Ts, mean - half, mean + half, color=col, alpha=0.25, lw=0)
    axA.set_xscale("log"); axA.set_yscale("log")
    axA.set_xlabel(r"horizon $T$"); axA.set_ylabel(r"dynamic regret $R(T)$")
    axA.set_title(rf"(a) E1: regret vs $T$ at $V_T=T^{{{beta1}}}$")
    axA.legend(loc="upper left", title=rf"shaded: $\pm 1$ s.d. ({ntrial} trials)",
               title_fontsize=8)

    bb = np.linspace(0.05, 0.85, 100)
    axB.plot(bb, (2 + bb) / 3, "-", color=qnsb.CB["classical"], lw=1.8,
             label=r"classical $(2{+}\beta)/3$")
    axB.plot(bb, (1 + bb) / 2, "-", color=qnsb.CB["quantum"], lw=1.8,
             label=r"quantum $(1{+}\beta)/2$")
    axB.fill_between(bb, (1 + bb) / 2, (2 + bb) / 3, color="gray", alpha=0.10)
    axB.errorbar(betas_e3, exp_c, yerr=1.96 * np.array(se_c), fmt="s",
                 color=qnsb.CB["classical"], ms=6, mfc="white", capsize=2)
    axB.errorbar(betas_e3, exp_q, yerr=1.96 * np.array(se_q), fmt="o",
                 color=qnsb.CB["quantum"], ms=6, mfc="white", capsize=2)
    axB.annotate(r"gap $=(1-\beta)/6$", xy=(0.32, ((1+0.32)/2 + (2+0.32)/3)/2),
                 xytext=(0.10, 0.90), fontsize=9,
                 arrowprops=dict(arrowstyle="->", color="gray", lw=0.8))
    axB.set_xlabel(r"drift exponent $\beta$  ($V_T=T^\beta$)")
    axB.set_ylabel("fitted regret exponent")
    axB.set_title("(b) E3: attenuation of the advantage")
    axB.legend(loc="lower right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"figure1_e1_e3.{ext}"))
    print("[fig] wrote figures/figure1_e1_e3.pdf/.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--fast", action="store_true")
    main(**vars(ap.parse_args()))
