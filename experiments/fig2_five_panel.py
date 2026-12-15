"""Panel drawing functions and the earlier five-panel layout.

Use fig2_camera_ready.py for the paper. It places the arm sweep in
Figure S2 and keeps four panels in the main text.

* (a)-(c): the restart and query accounting at T = 10^6, from the submitted
  runs, as in experiments/fig2_replot.py (medians, 10-90 percentile bands,
  faint individual runs).  As in fig2_four_panel.py, (a) and (b) show only the
  slope-1/2 guide: on this family the classical fits are finite-horizon slopes,
  not the minimax exponent (docs/RESULTS.md, X1).
* (d): one estimation request on exact circuits (X6), as in
  fig2_four_panel.py: the best error against the drift per oracle call, with
  the slope guides 1/2 and 1/3 shifted off the points.
* (e): the horizon sweep on the switching-leader family (X2H), as in
  x2h_analyze.py: mean regret relative to uniform random play on the same
  paths, every method at its tuned window.  Blue: the quantum surrogate at
  V_T = 30 (filled) and 250 (open); orange: the matched classical surrogate;
  grey: SE-restart, SW-UCB, D-UCB and Rexp3 on actual rewards.  The appendix
  figure (figures/x2h_horizon.pdf) names every method.

All text is 9 pt at the printed width and is converted to outlines
(qnsb/plotting.py), so the PDF embeds no fonts.

    python experiments/fig2_five_panel.py      # figures/fig2_five_panel.pdf
"""

from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import fig2_replot as F2  # noqa: E402
import x2h_analyze as XA  # noqa: E402
import x6_request_accuracy as X6  # noqa: E402
from qnsb import plotting as P  # noqa: E402

DOTTED = (0, (1.2, 1.6))
BASELINES = ("se_restart", "sw_ucb", "d_ucb", "rexp3")


def panels_ab(axes, m):
    for ax, exp, xlabel, title in ((axes[0], "budget", r"budget $V_T$", "(a) budget"),
                                   (axes[1], "arms", r"arms $K$", "(b) arms")):
        xs, a = m[(exp, "quantum", "")]
        mq = F2.draw(ax, xs, a, P.BLUE, "o", "-", "quantum")
        F2.guide(ax, xs, mq, 0.5, P.BLUE, r"slope $1/2$")
        xs, a = m[(exp, "classical", "")]
        F2.draw(ax, xs, a, P.ORANGE, "s", "--", "classical")
        ax.set_yscale("log")
        if exp == "arms":
            ax.set_xscale("log", base=2)
            ax.set_xticks([4, 16, 64, 256])
            ax.set_xticklabels(["4", "16", "64", "256"])
            ax.minorticks_off()
        else:
            ax.set_xscale("log")
        ax.set_xlabel(xlabel, labelpad=1.5)
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("dynamic regret")
    axes[1].set_ylabel("dynamic regret")


def panel_c(ax, m):
    budgets = sorted({float(k[2]) for k in m if k[0] == "window"})
    top = 0.0
    for i, b in enumerate(budgets):
        xs, a = m[("window", "quantum", f"{b:g}")]
        anorm = a / np.maximum(a.min(axis=1, keepdims=True), 1e-12)
        F2.draw(ax, xs, anorm, P.BLUE_RAMP[i], P.MARKERS[i], P.LINESTYLES[i], rf"${b:g}$",
                show_runs=False, band_alpha=0.10)
        top = max(top, np.median(anorm, axis=0).max())
    ax.axvline(1.0, color=P.GRAY, ls=":", lw=1.0)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1 / 8, 1 / 2, 2, 8])
    ax.set_xticklabels([r"$\frac{1}{8}$", r"$\frac{1}{2}$", "2", "8"])
    ax.minorticks_off()
    ax.set_xlabel(r"window $w/w^\star$", labelpad=1.5)
    ax.set_ylabel("regret / minimum")
    ax.set_title("(c) window", loc="left")
    ax.legend(loc="upper right", bbox_to_anchor=(1.06, 1.04), ncol=1, handlelength=1.0,
              borderaxespad=0.0, labelspacing=0.1, handletextpad=0.3, title=r"$V_T$",
              title_fontsize=P.TEXT_PT)
    ax.set_ylim(0.9, top * 1.08)


def panel_d(ax, best):
    for side, color, marker, ls, exp, shift in (("quantum", P.BLUE, "o", "-", 0.5, 0.5),
                                                ("classical", P.ORANGE, "s", "--", 1 / 3, 2.0)):
        v = np.array([b[0] for b in best[side]])
        e = np.array([b[1] for b in best[side]])
        ax.plot(v, e, marker=marker, ls=ls, color=color, lw=1.5, ms=3.6, markevery=2, zorder=3)
        # guide fitted through the points as in (a) and (b), then shifted off them
        c = np.exp(np.mean(np.log(e) - exp * np.log(v)))
        ax.plot(v, shift * c * v ** exp, ls=DOTTED, color=color, lw=1.1, zorder=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([1e-9, 1e-6, 1e-3])
    ax.minorticks_off()
    ax.set_xlabel(r"drift per call $v$", labelpad=1.5)
    ax.set_ylabel("request error")
    ax.set_title("(d) exact circuits", loc="left")


def panel_e(ax, rows):
    from matplotlib.ticker import NullFormatter
    pts = sorted({r["V"] for r in rows})
    for V, filled in zip(pts, (True, False)):
        sub = sorted((r for r in rows if r["V"] == V), key=lambda r: r["T"])
        Ts = [r["T"] for r in sub]
        for mth in BASELINES:
            ax.plot(Ts, [r[mth + "_rel"] for r in sub], color=P.LIGHT_GRAY, lw=0.9, zorder=1)
        ax.plot(Ts, [r["classical_sur_rel"] for r in sub], color=P.ORANGE, marker="s", ls="--",
                lw=1.5, ms=3.6, mfc=P.ORANGE if filled else "white", zorder=2)
        ax.plot(Ts, [r["quantum_c1_rel"] for r in sub], color=P.BLUE, marker="o", ls="-",
                lw=1.5, ms=3.6, mfc=P.BLUE if filled else "white", zorder=3)
        last = sub[-1]
        ax.annotate(rf"${V:g}$", (last["T"], last["quantum_c1_rel"]),
                    xytext=(4, 0), textcoords="offset points", ha="left", va="center",
                    color=P.BLUE)
    ax.set_xscale("log")
    ax.set_xticks([1e6, 1e7, 1e8, 1e9])
    ax.set_xlim(6e5, 5e9)  # room for the V_T labels right of the last points
    ax.minorticks_off()
    ax.set_yscale("log")
    ax.set_ylim(0.28, 1.1)
    ax.set_yticks([0.3, 0.5, 1.0])
    ax.set_yticklabels(["0.3", "0.5", "1"])
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"horizon $T$", labelpad=1.5)
    ax.set_ylabel("regret / random play")
    ax.set_title("(e) horizon", loc="left")


def main():
    P.style()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    m = F2.load("submitted")
    best = X6.best_designs(X6.read(os.path.join(X6.OUT, "x6_requests.partial.csv")))
    test, sel, _ = XA.load()
    rows = XA.analyse(test, sel)
    fig, axes = plt.subplots(1, 5, figsize=(P.FULL_WIDTH - 0.08, 1.62),
                             gridspec_kw={"wspace": 0.66, "left": 0.07, "right": 0.995,
                                          "bottom": 0.2, "top": 0.86})
    panels_ab(axes[:2], m)
    panel_c(axes[2], m)
    panel_d(axes[3], best)
    panel_e(axes[4], rows)
    handles = [Line2D([], [], color=P.BLUE, marker="o", ls="-", lw=1.5, ms=4.2),
               Line2D([], [], color=P.BLUE, ls=DOTTED, lw=1.1),
               Line2D([], [], color=P.ORANGE, marker="s", ls="--", lw=1.5, ms=4.2),
               Line2D([], [], color=P.ORANGE, ls=DOTTED, lw=1.1),
               Line2D([], [], color=P.LIGHT_GRAY, lw=0.9)]
    labels = ["quantum", r"slope $1/2$", "classical", r"slope $1/3$",
              "other classical methods"]
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.985), ncol=5,
               handlelength=2.4, columnspacing=1.6, borderaxespad=0.0)
    return P.save(fig, os.path.join(ROOT, "figures", "fig2_five_panel.pdf"))


if __name__ == "__main__":
    print(main())
