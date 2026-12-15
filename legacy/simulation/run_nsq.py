"""Exploratory non-stationary MAB diagnostic through horizon T = 10^9.

Radius-halving UCB restart surrogate under quantum and classical estimator-cost
ledgers, hard-restarted at the corresponding window, on drifting environments;
dynamic regret vs horizon T at V_T = T^beta. This is not a gate-level simulation
or an implementation of Algorithm 1.

Two views of the same data:
  (a) log-log regret vs T;
  (b) the paired ratio R_classical(T)/R_quantum(T).

The T=10^9 points are cached to results/nsq_cache_v2.json and
computed incrementally: re-run this script until it reports "all points cached; wrote figure."
Each run computes as much as fits in a time budget, saves, and resumes next time.

Run (repeat until it plots):  python run_nsq.py
"""
import os, sys, csv, json, tempfile, time
import numpy as np
_MPL_CACHE = os.path.join(tempfile.gettempdir(), "qnsb-matplotlib-cache")
os.makedirs(_MPL_CACHE, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", _MPL_CACHE)
os.environ.setdefault("XDG_CACHE_HOME", _MPL_CACHE)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nsq_sim as S

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "results", "nsq_cache_v2.json")
K, SIGMA, DELTA = 4, 0.5, 0.05
S1 = K * SIGMA
QMASS = K + S1
S2 = SIGMA * np.sqrt(K)
NTRIAL = 12
TS = [1e6, 3e6, 1e7, 3e7, 1e8, 3e8, 1e9]
BETAS = [0.2, 0.5]
BUDGET_SEC = 240
CB = {"quantum": "#0072B2", "classical": "#D55E00"}
BETA_COL = {0.2: "#009E73", 0.5: "#7d3c98"}


def load():
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    if os.path.exists(CACHE):
        return json.load(open(CACHE))
    return {}


def key(beta, pricing, T):
    return f"{beta}|{pricing}|{T:.0f}"


def compute(cache):
    """Fill missing points within the time budget. Returns True if all cached."""
    t0 = time.time()
    jobs = [(b, pr, T) for T in TS for b in BETAS for pr in ("quantum", "classical")]
    for b, pr, T in jobs:
        k = key(b, pr, T)
        if k in cache and len(cache[k]) >= NTRIAL:
            continue
        if time.time() - t0 > BUDGET_SEC:
            return False
        vals = list(cache.get(k, []))
        for j in range(len(vals), NTRIAL):
            if time.time() - t0 > BUDGET_SEC:
                cache[k] = vals
                with open(CACHE, "w") as f:
                    json.dump(cache, f)
                return False
            env = S.env_random_walk(T, K, SIGMA, T ** b, np.random.default_rng(20260728 + 101 * j))
            complexity = QMASS if pr == "quantum" else S2
            w = S.coherence_window(complexity, T, env.V_T, pr)
            vals.append(S.restart_regret(env, T, w, pr, np.random.default_rng(7 + j), delta=DELTA)["total"])
            cache[k] = vals
            with open(CACHE, "w") as f:
                json.dump(cache, f)
            print(f"  cached {k} trial {j + 1}/{NTRIAL}  regret={vals[-1]:.3e}")
    return True


def stat(cache, beta, pricing):
    med, lo, hi = [], [], []
    for T in TS:
        base = np.asarray(cache[key(beta, pricing, T)], float)
        med.append(np.median(base))
        lo.append(np.quantile(base, 0.10))
        hi.append(np.quantile(base, 0.90))
    return np.array(med), np.array(lo), np.array(hi)


def write_raw(cache):
    """Export the cached genuine trials in analysis-friendly long form."""
    path = os.path.join(HERE, "results", "nsq_regret_vs_T_raw.csv")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["beta", "pricing", "T", "target_V_T", "trial", "regret"]
        )
        writer.writeheader()
        for beta in BETAS:
            for pricing in ("quantum", "classical"):
                for T in TS:
                    for trial, regret in enumerate(cache.get(key(beta, pricing, T), [])):
                        writer.writerow(
                            {"beta": beta, "pricing": pricing, "T": T,
                             "target_V_T": T ** beta, "trial": trial, "regret": regret}
                        )
    return path


def plot(cache):
    plt.rcParams.update({"font.size": 11, "font.family": "serif", "mathtext.fontset": "cm",
                         "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 150,
                         "savefig.dpi": 220, "pdf.fonttype": 42, "legend.framealpha": 0.9,
                         "text.usetex": True,
                         "text.latex.preamble": r"\usepackage{newtxtext,newtxmath}"})
    Ts = np.array(TS)
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(10.0, 3.3))
    b = 0.5
    for pr, fmt in (("classical", "s-"), ("quantum", "o-")):
        m, lo, hi = stat(cache, b, pr); sl, _ = S.fit_slope(Ts, m)
        trial_matrix = np.array([cache[key(b, pr, T)] for T in TS], float).T
        for trajectory in trial_matrix[:6]:
            axA.plot(Ts, trajectory, color=CB[pr], alpha=0.08, lw=0.65, zorder=1)
        axA.plot(Ts, m, fmt, color=CB[pr], ms=6, lw=1.6,
                 label=rf"{pr} (fit {sl:.2f})", zorder=3)
        axA.fill_between(Ts, lo, hi, color=CB[pr], alpha=0.34, lw=0, zorder=2)
        axA.plot(Ts, lo, color=CB[pr], alpha=0.42, lw=0.65, zorder=2)
        axA.plot(Ts, hi, color=CB[pr], alpha=0.42, lw=0.65, zorder=2)
    axA.set_xscale("log"); axA.set_yscale("log")
    axA.set_xlabel(r"horizon $T$"); axA.set_ylabel(r"dynamic regret $R(T)$")
    axA.set_title(rf"(a) regret vs $T$, $V_T=T^{{{b}}}$", fontsize=10.5)
    axA.legend(loc="upper left", fontsize=9)

    for b in (0.5, 0.2):
        ratios = [np.asarray(cache[key(b, "classical", T)], float) /
                  np.asarray(cache[key(b, "quantum", T)], float) for T in TS]
        ratio = np.array([np.median(x) for x in ratios])
        rlo = np.array([np.quantile(x, 0.10) for x in ratios])
        rhi = np.array([np.quantile(x, 0.90) for x in ratios])
        rq, _, _ = stat(cache, b, "quantum"); rc, _, _ = stat(cache, b, "classical")
        for trial in range(min(6, NTRIAL)):
            trajectory = np.array([x[trial] for x in ratios])
            axB.plot(Ts, trajectory, color=BETA_COL[b], alpha=0.08, lw=0.65, zorder=1)
        axB.plot(Ts, ratio, "o-", color=BETA_COL[b], ms=6, lw=1.6,
                 label=rf"$V_T=T^{{{b}}}$", zorder=3)
        axB.fill_between(Ts, rlo, rhi, color=BETA_COL[b], alpha=0.32, lw=0, zorder=2)
        axB.plot(Ts, rlo, color=BETA_COL[b], alpha=0.42, lw=0.65, zorder=2)
        axB.plot(Ts, rhi, color=BETA_COL[b], alpha=0.42, lw=0.65, zorder=2)
        print(f"[beta={b}] ratio {ratio[0]:.2f} -> {ratio[-1]:.2f}  "
              f"(fit q={S.fit_slope(Ts,rq)[0]:.3f}, c={S.fit_slope(Ts,rc)[0]:.3f})")
    axB.axhline(1.0, color="gray", ls=":", lw=1)
    axB.set_xscale("log")
    axB.set_xlabel(r"horizon $T$")
    axB.set_ylabel(r"regret ratio  $R_{\mathrm{classical}}/R_{\mathrm{quantum}}$")
    axB.set_title("(b) paired classical / quantum regret ratio", fontsize=10.5)
    axB.legend(loc="upper left", fontsize=9)
    fig.text(0.5, 0.005,
             r"median; empirical 10--90 percentile shadow; 12 paired trials; faint lines are individual runs",
             ha="center", fontsize=8.2)
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, "figures", f"nsq_sim.{ext}"))
    print("[fig] wrote figures/nsq_sim.pdf/.png")


def main():
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    cache = load()
    done = compute(cache)
    raw_path = write_raw(cache)
    n_have = sum(1 for b in BETAS for pr in ("quantum", "classical") for T in TS
                 if key(b, pr, T) in cache and len(cache[key(b, pr, T)]) >= NTRIAL)
    n_tot = len(BETAS) * 2 * len(TS)
    print(f"[cache] {n_have}/{n_tot} points")
    print(f"[data] {raw_path}")
    if done:
        plot(cache)
        print("all points cached; wrote figure.")
    else:
        print("time budget hit; re-run to continue.")


if __name__ == "__main__":
    main()
