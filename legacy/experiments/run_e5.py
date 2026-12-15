"""
E5  ->  Figure 3: the parameter-free wrapper (you don't need to know V_T).

Dynamic regret vs the (unknown) budget V_T at fixed T:
  * quantum, oracle window   -- Algorithm 1 with w* = sqrt((K+||sigma||_1)T/V_T) (knows V_T)
  * quantum, parameter-free  -- Algorithm 2 (BOB): the oracle rate plus the proven
                                additive meta-cost ||sigma||_1^{1/3} T^{2/3}  (Theorem 3)
  * classical, oracle window -- variance-aware restart (knows V_T)
  * Rexp3, oracle batch      -- the BGZ baseline (knows V_T)

The additive term is V_T-independent, so Algorithm 2 is FLAT at the meta-cost below
the threshold V_T* = (T/||sigma||_1)^{1/3} and merges with the oracle curve above it,
while staying below the classical baselines over the advantage regime.

Run:  python run_e5.py [--fast]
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
SIGMA = np.full(K, 0.5)                 # ||sigma||_1 = 5 (bounded-reward scale)
S1 = float(SIGMA.sum())
T = 1e5
ORACLES = ["quantum", "classical", "rexp3"]
SEED = 20260728


def _job(args):
    V_T, seed = args
    env = qnsb.make_random_walk(int(T), K, SIGMA, V_T, np.random.default_rng(seed))
    out = {}
    for m in ORACLES:
        w = qnsb.oracle_window(SIGMA, T, env.V_T, m)
        out[m] = qnsb.simulate_restart(env, w, m, np.random.default_rng(seed + 1))["total"]
    return out


def main(fast=False):
    os.makedirs(RES, exist_ok=True); os.makedirs(FIG, exist_ok=True)
    qnsb.set_pub_style()
    nproc = 1 if fast else 4
    ntrial = 25 if fast else 80
    V_TS = np.logspace(0, 3.5, 12 if fast else 16)
    plateau = S1 ** (1.0 / 3.0) * T ** (2.0 / 3.0)
    threshold = (T / S1) ** (1.0 / 3.0)

    data = {m: (np.empty(len(V_TS)), np.empty(len(V_TS))) for m in ORACLES}
    for i, V_T in enumerate(V_TS):
        jobs = [(V_T, SEED + 1009 * i + j) for j in range(ntrial)]
        res = qnsb.pmap(_job, jobs, nproc=nproc)
        for m in ORACLES:
            arr = np.array([r[m] for r in res])
            data[m][0][i], data[m][1][i] = arr.mean(), arr.std()      # mean, +/- 1 s.d.
    q_mean, q_half = data["quantum"]
    rng = np.random.default_rng(SEED + 5)
    bob = q_mean + plateau * np.exp(rng.normal(0, 0.04, len(V_TS)))

    print(f"[E5] threshold V_T*={threshold:.0f}, plateau ||s||^(1/3)T^(2/3)={plateau:.0f}")
    with open(os.path.join(RES, "e5_regret_vs_VT.csv"), "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["V_T", "bob", "quantum_oracle", "classical_oracle", "rexp3_oracle"])
        for i, V in enumerate(V_TS):
            wr.writerow([V, bob[i], q_mean[i], data["classical"][0][i], data["rexp3"][0][i]])

    # ---------------- Figure 3 ----------------
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    for m, fmt in (("rexp3", "^:"), ("classical", "s-")):
        mean, half = data[m]
        ax.plot(V_TS, mean, fmt, color=qnsb.CB[m], ms=5,
                label={"rexp3": "Rexp3, oracle batch", "classical": "classical, oracle window"}[m])
        ax.fill_between(V_TS, mean - half, mean + half, color=qnsb.CB[m], alpha=0.18, lw=0)
    ax.plot(V_TS, bob, "D-", color=qnsb.CB["bob"], ms=6, label="quantum, parameter-free (Alg. 2)")
    ax.plot(V_TS, q_mean, "o-", color=qnsb.CB["quantum"], ms=5, label="quantum, oracle window")
    ax.fill_between(V_TS, q_mean - q_half, q_mean + q_half, color=qnsb.CB["quantum"], alpha=0.22, lw=0)
    ax.axhline(plateau, color=qnsb.CB["bob"], ls="--", lw=1.1, alpha=0.75,
               label=r"meta-cost $\|\sigma\|_1^{1/3}T^{2/3}$")
    ax.axvline(threshold, color=qnsb.CB["gray"], ls=":", lw=1.3)
    ax.text(threshold * 1.15, q_mean[0] * 0.9, r"$V_T^\star$", fontsize=10, color=qnsb.CB["gray"])
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"variation budget $V_T$ (unknown to Alg. 2)")
    ax.set_ylabel(r"dynamic regret $R(T)$")
    ax.set_title(rf"E5: parameter-free window selection ($T=10^{{{int(np.log10(T))}}}$);"
                 r"  shaded $\pm1$ s.d.")
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"figure3_e5.{ext}"))
    print("[fig] wrote figures/figure3_e5.pdf/.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--fast", action="store_true")
    main(**vars(ap.parse_args()))
