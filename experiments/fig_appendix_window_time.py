"""Appendix figure: the window trade-off at two levels (window sweep + X6).

(a) The appendix's window sweep (Appendix I, ``nsq_coherence``), redrawn from
    its cached runs for the Author Kit: restart learner with the UCB-style
    surrogate, K = 4, sigma = 1/2, T = 10^8, V_T = T^beta for beta in
    {0.2, 0.3, 0.4, 0.5}, 4 runs per window.  Regret over the minimum of the
    median curve, against w / w*, with w* = sqrt(Q_sigma T / V_T) and
    Q_sigma = K + ||sigma||_1 = 6.  Median and 10-90 percentile band, as in the
    submitted figure (legacy/simulation/run_coh.py; same data, same scaling).
(b) X6 at three drift rates: the error of one estimation request against its
    length in oracle calls, which is its duration in rounds.  Quantum: exact
    amplitude-estimation circuits at the best vote count R, the grid size M
    varied; classical: sample mean.  Worst case over starting means.  Large
    markers: each curve's best request.  Dotted lines: slope -1 and -1/2
    through those optima.  Each rate is labelled above its classical branch.

    python experiments/fig_appendix_window_time.py
        # figures/appendix_window_time.pdf
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import x6_request_accuracy as X6  # noqa: E402
from qnsb import plotting as P  # noqa: E402

COH = os.path.join(ROOT, "legacy", "simulation", "results", "coh_cache_v2.json")
K, SIGMA, T = 4, 0.5, 1e8
QMASS = K + K * SIGMA
BETAS = (0.2, 0.3, 0.4, 0.5)
NTRIAL = 4
U_RATES = (1e-4, 1e-6, 1e-8)


def wstar(beta):
    """legacy nsq_sim.coherence_window(QMASS, T, T**beta, "quantum")"""
    return float(np.clip(np.sqrt(QMASS * T / T ** beta), 2.0, T))


def load_windows():
    cache = json.load(open(COH))
    out = {}
    for b in BETAS:
        ws = sorted(float(k.split("|")[1]) for k in cache if float(k.split("|")[0]) == b)
        runs = np.array([cache[f"{b}|{w:g}"][:NTRIAL] for w in ws], float)   # (window, run)
        out[b] = (np.array(ws), runs)
    return out


def panel_windows(ax):
    for i, b in enumerate(BETAS):
        ws, runs = load_windows()[b]
        med = np.median(runs, axis=1)
        lo, hi = np.quantile(runs, 0.10, axis=1), np.quantile(runs, 0.90, axis=1)
        x, top = ws / wstar(b), med.min()
        ax.fill_between(x, lo / top, hi / top, color=P.BLUE_RAMP[i], alpha=0.14, lw=0, zorder=2)
        ax.plot(x, med / top, marker=P.MARKERS[i], ls=P.LINESTYLES[i], color=P.BLUE_RAMP[i],
                lw=1.4, ms=3.4, label=rf"$T^{{{b}}}$", zorder=3)
    ax.axvline(1.0, color=P.GRAY, ls=":", lw=1.0)
    ax.text(0.88, 0.95, r"$w^\star$", transform=ax.get_xaxis_transform(), ha="right",
            va="center", color=P.GRAY)
    ax.set_xscale("log")
    ax.set_xticks([0.01, 0.1, 1, 10])
    ax.set_xticklabels(["0.01", "0.1", "1", "10"])
    ax.set_xlabel(r"restart window $w/w^\star$")
    ax.set_ylabel("regret / minimum")
    ax.set_title(r"(a) restart window, $T=10^8$", loc="left")
    ax.legend(title=r"$V_T$", loc="upper right", ncol=2, handlelength=1.6,
              columnspacing=0.8, labelspacing=0.25, handletextpad=0.5, borderaxespad=0.1)


def panel_lengths(ax, rows):
    optima = {"quantum": [], "classical": []}
    for side, color, marker, ls in (("quantum", P.BLUE, "o", "-"),
                                    ("classical", P.ORANGE, "s", "--")):
        for v in U_RATES:
            v_key = min({r["v"] for r in rows}, key=lambda x: abs(np.log(x / v)))
            L, e = X6.u_curve(rows, side, v_key)
            step = 1 if side == "quantum" else 4
            ax.plot(L, e, ls=ls, color=color, lw=1.3, marker=marker, ms=3.0,
                    markevery=step, zorder=3)
            i = int(np.argmin(e))
            optima[side].append((L[i], e[i]))
            ax.plot(L[i], e[i], marker=marker, ms=6.5, color=color, mec="white", mew=0.8,
                    zorder=4)
            if side == "classical":         # label each rate above its classical branch
                ax.text(L[-1], e[-1] * 1.7, rf"$v=10^{{{int(round(np.log10(v)))}}}$",
                        ha="right", va="bottom", color="#191919")
    for side, color, slope, text in (("quantum", P.BLUE, -1.0, r"slope $-1$"),
                                     ("classical", P.ORANGE, -0.5, r"slope $-\frac{1}{2}$")):
        L, e = np.array(optima[side]).T
        c = np.exp(np.mean(np.log(e) - slope * np.log(L)))
        xs = np.array([L.min() / 4, L.max() * 4])
        ax.plot(xs, c * xs ** slope, ls=(0, (1.2, 1.6)), color=color, lw=1.0, zorder=2)
        ax.text(xs[1] * 1.3, c * xs[1] ** slope, text, ha="left", va="center",
                color="#191919")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("request length (oracle calls = rounds)")
    ax.set_ylabel("request error")
    ax.set_title("(b) request length, exact circuits", loc="left")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=P.BLUE, ls="-", marker="o", ms=3.0, lw=1.3),
               Line2D([], [], color=P.ORANGE, ls="--", marker="s", ms=3.0, lw=1.3),
               Line2D([], [], color=P.GRAY, ls="", marker="o", ms=6.5, mec="white")]
    ax.legend(handles, ["quantum circuit", "classical mean", "best length"],
              loc="lower left", handlelength=2.0, labelspacing=0.25, borderaxespad=0.1)


def main():
    P.style()
    import matplotlib.pyplot as plt
    rows = X6.read(os.path.join(X6.OUT, "x6_requests.partial.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(P.FULL_WIDTH, 2.6),
                             gridspec_kw={"wspace": 0.28})
    panel_windows(axes[0])
    panel_lengths(axes[1], rows)
    return P.save(fig, os.path.join(ROOT, "figures", "appendix_window_time.pdf"))


if __name__ == "__main__":
    print(main())
