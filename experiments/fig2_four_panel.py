"""Earlier layout with the arm sweep in panel (b) and exact circuits in (d).

Use fig2_camera_ready.py for the paper and its appendix.

Panels (a)-(c) are Figure 2 as redrawn for the Author Kit
(experiments/fig2_replot.py, same data and code), except that (a) and (b) drop
the classical slope-1/3 guide: on this family the classical fits are
finite-horizon slopes, not the minimax exponent (docs/RESULTS.md, X1; decided
2026-12-08).  Panel (d) comes from X6
(experiments/x6_request_accuracy.py): the smallest error one estimation request
can reach when the mean drifts by v per oracle call, with each side's design
tuned per v.  Quantum: exact output law of amplitude-estimation circuits
(grid size and vote count tuned); classical: sample mean (length tuned).  The
slope guides are the theory's 1/2 and 1/3, the per-round versions of the
sqrt(T) and T^(2/3) rates (v = V_T / T); they are fitted as in panels (a) and
(b) and drawn shifted off the points (quantum x1/2, classical x2) so that the
points do not hide them.  The
legend of panel (a) moves above the four panels, which share it.

    python experiments/fig2_four_panel.py      # figures/fig2_four_panel.pdf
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
import x6_request_accuracy as X6  # noqa: E402
from qnsb import plotting as P  # noqa: E402


def panel_d(ax, best):
    for side, color, marker, ls, exp, shift in (("quantum", P.BLUE, "o", "-", 0.5, 0.5),
                                                ("classical", P.ORANGE, "s", "--", 1 / 3, 2.0)):
        v = np.array([b[0] for b in best[side]])
        e = np.array([b[1] for b in best[side]])
        ax.plot(v, e, marker=marker, ls=ls, color=color, lw=1.5, ms=3.6, markevery=2,
                zorder=3)
        # the guide is fitted through the points as in (a) and (b), then shifted
        # off them (quantum below, classical above): the points follow it so
        # closely that it would be hidden
        c = np.exp(np.mean(np.log(e) - exp * np.log(v)))
        ax.plot(v, shift * c * v ** exp, ls=(0, (1.2, 1.6)), color=color, lw=1.1, zorder=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([1e-9, 1e-7, 1e-5, 1e-3])
    ax.minorticks_off()
    ax.set_xlabel(r"drift per oracle call $v$")
    ax.set_ylabel("best request error")
    ax.set_title("(d) exact circuits", loc="left")


def main():
    P.style()
    import matplotlib.pyplot as plt
    best = X6.best_designs(X6.read(os.path.join(X6.OUT, "x6_requests.partial.csv")))
    fig, axes = plt.subplots(1, 4, figsize=(P.FULL_WIDTH, 2.3),
                             gridspec_kw={"wspace": 0.52})
    handles, labels = F2.panels_abc(axes[:3], F2.load("submitted"), compact=True,
                                    classical_guide=False)
    panel_d(axes[3], best)
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=4,
               handlelength=2.4, columnspacing=1.6, borderaxespad=0.0)
    return P.save(fig, os.path.join(ROOT, "figures", "fig2_four_panel.pdf"))


if __name__ == "__main__":
    print(main())
