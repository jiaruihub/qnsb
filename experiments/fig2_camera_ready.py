"""Rebuild the final Figure 2 and Figure S2 from the saved experiment runs.

The budget, window and arm sweeps use the submitted trials. Figure 2(c)
uses X6's single-estimate errors and Figure 2(d) uses X2H's tuned methods.
The arm sweep appears separately in the supplement.

    python experiments/fig2_camera_ready.py
"""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import fig2_five_panel as draft  # noqa: E402
import fig2_replot as sweeps  # noqa: E402
import x2h_analyze as horizon  # noqa: E402
import x6_request_accuracy as accuracy  # noqa: E402
from qnsb import plotting as P  # noqa: E402


def main():
    P.style()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    trials = sweeps.load("submitted")
    requests = accuracy.read(os.path.join(accuracy.OUT, "x6_requests.partial.csv"))
    test, selected, _ = horizon.load()
    fig, axes = plt.subplots(1, 4, figsize=(P.FULL_WIDTH - 0.08, 1.75),
                             gridspec_kw={"wspace": 0.50, "left": 0.065, "right": 0.995,
                                          "bottom": 0.19, "top": 0.87})
    appendix, arms = plt.subplots(figsize=(3.4, 2.3))

    # Use the same drawing code as the five-panel draft, but split the two
    # parameter sweeps across the main paper and the supplement.
    draft.panels_ab((axes[0], arms), trials)
    arms.set_title("", loc="left")
    arms.set_xlabel(r"arms $K$")
    arms.legend(loc="upper left", handlelength=2.4, labelspacing=0.2, borderaxespad=0.4)

    draft.panel_c(axes[1], trials)
    axes[1].set_title("(b) window", loc="left")
    axes[1].legend(loc="upper right", title=r"$V_T$", handlelength=1.2,
                   handletextpad=0.4, labelspacing=0.15, borderaxespad=0.2,
                   borderpad=0.25, frameon=True, framealpha=1, edgecolor="none")

    draft.panel_d(axes[2], accuracy.best_designs(requests))
    axes[2].set_title("(c) exact circuits", loc="left")

    draft.panel_e(axes[3], horizon.analyse(test, selected))
    axes[3].set_title("(d) horizon", loc="left")
    axes[3].set_xlim(6e5, 4e9)

    handles, labels = axes[0].get_legend_handles_labels()
    handles.extend([Line2D([], [], color=P.ORANGE, ls=draft.DOTTED, lw=1.1),
                    Line2D([], [], color=P.LIGHT_GRAY, lw=0.9)])
    labels.extend([r"slope $1/3$", "other classical methods"])
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.985), ncol=5,
               handlelength=2.4, columnspacing=1.8, borderaxespad=0.0)

    for chart, name in ((fig, "fig2_camera_ready"), (appendix, "appendix_arm_sweep")):
        print(P.save(chart, os.path.join(ROOT, "figures", name + ".pdf")))
        plt.close(chart)


if __name__ == "__main__":
    main()
