"""
E4 and E6  ->  supplementary figures 4 and 5.

E4 (variance-awareness): K=64, fixed budget; sweep ||sigma||_1 by global scaling
   for four heterogeneous deviation profiles.  Regret scales as sqrt(||sigma||_1)
   and -- the point -- is insensitive to the profile SHAPE at fixed ||sigma||_1:
   the empirical face of the heterogeneous lower bound (Theorem 2).  Uses the
   explicit elimination subroutine ('micro'), so the Delta_k*(sigma_k/Delta_k)
   cancellation that aggregates any profile to ||sigma||_1 is exercised, not assumed.
   (At simulable horizons the fitted slope reads ~0.45, consistent with 1/2.)

E6 (adversarial burst): the entire budget is spent in a short window.  The quantum
   restart's per-block accounting charges each block its own variation, so total
   regret matches the spread-out case at the same V_T (the "no uniform drift-rate"
   claim).  A per-block trace shows the drift spike is localized to the burst.

Run:  python run_e4_e6.py [--fast]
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
SEED = 20260728
PROFILES = ["uniform", "dyadic", "dominant", "two_scale"]
PLABEL = {"uniform": "uniform", "dyadic": "dyadic-geometric",
          "dominant": "dominant-arm", "two_scale": "two-scale"}
PCOL = dict(zip(PROFILES, qnsb.CB_SEQ))
E4_K, E4_T, E4_VT = 64, 1e6, 1e3
E6_K, E6_BETA = 10, 0.5


def _e4_job(args):
    pf, s1, seed = args
    sig = qnsb.sigma_profile(pf, E4_K, s1=s1)
    env = qnsb.make_random_walk(int(E4_T), E4_K, sig, E4_VT, np.random.default_rng(seed))
    w = qnsb.oracle_window(sig, E4_T, env.V_T, "quantum")
    return qnsb.simulate_restart(env, w, "quantum", np.random.default_rng(seed + 1),
                                 model="micro")["total"]


def _e6_job(args):
    maker, T, seed = args
    mk = qnsb.make_random_walk if maker == "spread" else qnsb.make_burst
    env = mk(int(T), E6_K, np.full(E6_K, 0.5), T ** E6_BETA, np.random.default_rng(seed))
    w = qnsb.oracle_window(np.full(E6_K, 0.5), T, max(env.V_T, 1.0), "quantum")
    return qnsb.simulate_restart(env, w, "quantum", np.random.default_rng(seed + 1))["total"]


def e4(fast, nproc):
    ntrial = 8 if fast else 30
    S1S = np.array([16, 32, 64, 128, 256.0])
    data = {}
    for pf in PROFILES:
        m = np.empty(len(S1S)); h = np.empty(len(S1S))
        for i, s1 in enumerate(S1S):
            jobs = [(pf, s1, SEED + 17 * i + j) for j in range(ntrial)]
            arr = np.array(qnsb.pmap(_e4_job, jobs, nproc=nproc))
            m[i] = arr.mean(); h[i] = arr.std()                          # +/- 1 s.d.
        data[pf] = (m, h)
        print(f"[E4] {pf:11s} slope={qnsb.fit_slope_se(S1S, m)[0]:.3f}")
    with open(os.path.join(RES, "e4_regret_vs_s1.csv"), "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["profile", "s1", "regret_mean", "regret_sd"])
        for pf in PROFILES:
            for i, s1 in enumerate(S1S):
                wr.writerow([pf, s1, data[pf][0][i], data[pf][1][i]])

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(9.6, 4.0))
    for pf in PROFILES:
        m, h = data[pf]
        axA.plot(S1S, m, "o-", color=PCOL[pf], label=PLABEL[pf])
        axA.fill_between(S1S, m - h, m + h, color=PCOL[pf], alpha=0.15, lw=0)
    ref = data["uniform"][0][0] * np.sqrt(S1S / S1S[0])
    axA.plot(S1S, ref, "k--", lw=1.3, alpha=0.7, label=r"$\propto\sqrt{\|\sigma\|_1}$")
    axA.set_xscale("log"); axA.set_yscale("log")
    axA.set_xlabel(r"$\|\sigma\|_1$"); axA.set_ylabel(r"dynamic regret $R(T)$")
    axA.set_title(r"(a) E4: $\sqrt{\|\sigma\|_1}$ scaling (shaded $\pm1$ s.d.)")
    axA.legend(loc="lower right", fontsize=8)
    idx = list(S1S).index(64.0); base = data["uniform"][0][idx]
    xs = np.arange(len(PROFILES))
    axB.bar(xs, [data[pf][0][idx] / base for pf in PROFILES],
            yerr=[data[pf][1][idx] / base for pf in PROFILES],
            color=[PCOL[pf] for pf in PROFILES], alpha=0.85, capsize=3)
    axB.axhline(1.0, color="k", ls="--", lw=1)
    axB.set_xticks(xs); axB.set_xticklabels([PLABEL[pf] for pf in PROFILES], rotation=20, ha="right", fontsize=8)
    axB.set_ylabel("regret / uniform"); axB.set_ylim(0, 1.6)
    axB.set_title(r"(b) E4: profile-insensitivity at $\|\sigma\|_1{=}64$")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"figure4_e4.{ext}"))
    print("[fig] wrote figures/figure4_e4.pdf/.png")


def _trace(env, w, rng):
    w = float(max(w, 1.0)); T = env.T
    t0 = np.arange(0.0, T, w)[:-1]; t1 = t0 + w
    mu0 = env.mu_at(t0); kref = np.argmax(mu0, axis=1)
    B = qnsb.block_regret_law(env.sigma, w, "quantum", len(t0), rng)
    A = env.drift_regret(t0, t1, kref)
    return t0, B, A


def e6(fast, nproc):
    ntrial = 15 if fast else 60
    Ts = np.logspace(4, 6, 5)
    curves = {}
    for maker in ("spread", "burst"):
        m = np.empty(len(Ts)); h = np.empty(len(Ts))
        for i, T in enumerate(Ts):
            jobs = [(maker, T, SEED + 3 * j + i) for j in range(ntrial)]
            arr = np.array(qnsb.pmap(_e6_job, jobs, nproc=nproc))
            m[i] = arr.mean(); h[i] = arr.std()                          # +/- 1 s.d.
        curves[maker] = (m, h)
        print(f"[E6] {maker:8s} slope={qnsb.fit_slope_se(Ts, m)[0]:.3f}")

    Ttr = 1e6; rng = np.random.default_rng(SEED)
    env_b = qnsb.make_burst(int(Ttr), E6_K, np.full(E6_K, 0.5), Ttr ** E6_BETA, rng)
    w = qnsb.oracle_window(np.full(E6_K, 0.5), Ttr, max(env_b.V_T, 1.0), "quantum")
    tb, trB, trA = _trace(env_b, w, rng)

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(9.6, 4.0))
    lab = {"spread": ("uniform (spread)", qnsb.CB["quantum"], "o-"),
           "burst": ("burst (concentrated)", qnsb.CB["classical"], "s-")}
    for maker in ("spread", "burst"):
        m, h = curves[maker]; name, col, fmt = lab[maker]
        axA.plot(Ts, m, fmt, color=col, label=name)
        axA.fill_between(Ts, m - h, m + h, color=col, alpha=0.18, lw=0)
    axA.set_xscale("log"); axA.set_yscale("log")
    axA.set_xlabel(r"horizon $T$"); axA.set_ylabel(r"dynamic regret $R(T)$")
    axA.set_title("(a) E6: same $V_T$, spread vs concentrated")
    axA.legend(loc="upper left")
    axB.axvspan(0.45, 0.55, color="gray", alpha=0.2, label="burst window")
    axB.plot(tb / Ttr, trB, "-", color=qnsb.CB["quantum"], lw=0.8, alpha=0.7, label="learning")
    axB.plot(tb / Ttr, trA, "-", color=qnsb.CB["classical"], lw=1.1, label="drift")
    axB.set_xlabel(r"time $t/T$"); axB.set_ylabel("per-block regret")
    axB.set_title(r"(b) E6: per-block trace ($T=10^6$)")
    axB.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"figure5_e6.{ext}"))
    print("[fig] wrote figures/figure5_e6.pdf/.png")


def main(fast=False):
    os.makedirs(RES, exist_ok=True); os.makedirs(FIG, exist_ok=True)
    qnsb.set_pub_style()
    nproc = 1 if fast else 4
    e4(fast, nproc)
    e6(fast, nproc)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--fast", action="store_true")
    main(**vars(ap.parse_args()))
