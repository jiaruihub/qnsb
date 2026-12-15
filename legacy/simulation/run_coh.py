"""Exploratory coherence-window sweep using the UCB surrogate in nsq_sim.py.

Fix the horizon T and budget V_T=T^beta; sweep the hard-restart window w and measure
the surrogate's dynamic regret (quantum ledger). Theory predicts the minimizer is the
coherence window w* = sqrt((K+||sigma||_1) T / V_T): too-short blocks pay repeated
learning cost, too-long blocks let drift accumulate. We run two budgets so the
prediction is tested by the shift of the minimum with V_T (less drift -> longer w*).

Cached + resumable, like run_nsq.py:  python run_coh.py   (repeat until it plots).
"""
import os, sys, json, tempfile, time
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
CACHE = os.path.join(HERE, "results", "coh_cache_v2.json")
K, SIGMA, DELTA = 4, 0.5, 0.05
S1 = K * SIGMA
QMASS = K + S1
T = 1e8
BETAS = [0.2, 0.3, 0.4, 0.5]
NTRIAL = 4
# window grid brackets both predicted minima (~141 at beta=.5, ~2240 at beta=.2)
WS = [float(round(x)) for x in np.logspace(np.log10(24), np.log10(9000), 22)]
BUDGET_SEC = 240
BETA_COL = {0.2: "#009E73", 0.3: "#0072B2", 0.4: "#D55E00", 0.5: "#7d3c98"}


def load():
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    return json.load(open(CACHE)) if os.path.exists(CACHE) else {}


def key(beta, w):
    return f"{beta}|{w:.0f}"


def compute(cache):
    t0 = time.time()
    for b in BETAS:
        for w in WS:
            k = key(b, w)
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
                env = S.env_random_walk(T, K, SIGMA, T ** b, np.random.default_rng(4242 + 137 * j))
                vals.append(S.restart_regret(env, T, w, "quantum", np.random.default_rng(11 + j),
                                             delta=DELTA)["total"])
                cache[k] = vals
                with open(CACHE, "w") as f:
                    json.dump(cache, f)
                print(f"  cached {k} trial {j + 1}/{NTRIAL}  regret={vals[-1]:.3e}")
    return True


def curve(cache, beta, n_use):
    med, lo, hi = [], [], []
    for w in WS:
        base = np.asarray(cache[key(beta, w)][:n_use], float)
        med.append(np.median(base))
        lo.append(np.quantile(base, 0.10))
        hi.append(np.quantile(base, 0.90))
    return np.array(med), np.array(lo), np.array(hi)


def plot(cache, n_use):
    plt.rcParams.update({"font.size": 9, "font.family": "serif", "mathtext.fontset": "cm",
                         "axes.grid": True, "grid.alpha": 0.25, "savefig.dpi": 220,
                         "pdf.fonttype": 42, "legend.framealpha": 0.9,
                         "text.usetex": True,
                         "text.latex.preamble": r"\usepackage{newtxtext,newtxmath}"})
    ws = np.array(WS)
    fig, ax = plt.subplots(figsize=(3.35, 2.9))
    ratios = []
    for b in BETAS:
        m, lo_raw, hi_raw = curve(cache, b, n_use)
        wstar = S.coherence_window(QMASS, T, T ** b, "quantum")
        norm = m / m.min()
        lo, hi = lo_raw / m.min(), hi_raw / m.min()
        x = ws / wstar                                   # rescale by the coherence window
        ax.plot(x, norm, "o-", color=BETA_COL[b], ms=3.5, lw=1.3,
                label=rf"$T^{{{b}}}$")
        ax.fill_between(x, lo, hi, color=BETA_COL[b], alpha=0.22, lw=0)
        r = ws[int(np.argmin(m))] / wstar
        ratios.append(r)
        print(f"[beta={b}] V_T={T**b:.0f}  w*={wstar:.0f}  argmin/w*={r:.2f}")
    ax.axvline(1.0, color="gray", ls="--", lw=1.2)
    ax.set_xscale("log")
    ax.set_ylim(0.96, 7.4)
    ax.text(1.18, 6.0, r"asymptotic $w^\star$", rotation=90,
            fontsize=7.5, color="dimgray", va="top")
    ax.set_xlabel(r"restart window / coherence window  $w/w^\star$")
    ax.set_ylabel(r"regret $/\ \min_w$ regret")
    ax.legend(title=r"budget $V_T$", loc="upper right", fontsize=7.8, ncol=2,
              title_fontsize=7.8, handlelength=1.1, columnspacing=0.9, labelspacing=0.3)
    fig.text(0.5, 0.005,
             rf"median with empirical 10--90 percentile shadow ({n_use} genuine trials per point)",
             ha="center", fontsize=7.2)
    fig.tight_layout(rect=(0, 0.055, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, "figures", f"nsq_coherence.{ext}"))
    print(f"[fig] wrote nsq_coherence  (mean argmin/w*={np.mean(ratios):.2f})")


def main():
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    cache = load()
    done = compute(cache)
    have = sum(1 for b in BETAS for w in WS if key(b, w) in cache and len(cache[key(b, w)]) >= NTRIAL)
    n_common = min(len(cache.get(key(b, w), [])) for b in BETAS for w in WS)
    print(f"[cache] {have}/{len(BETAS) * len(WS)} points")
    if n_common:
        plot(cache, n_common)
    if done:
        print("all points cached; wrote figure.")
    else:
        print(f"time budget hit; figure uses the common {n_common} genuine trials; re-run to continue.")


if __name__ == "__main__":
    main()
