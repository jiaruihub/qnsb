"""Re-render figure6_scaling_sweeps from the cached raw trials.

Same data, same estimators, same visual conventions as run_scaling_sweeps.py.
The only changes are physical: the figure is drawn at the width it is actually
printed (so no down-scaling shrinks the type) and every font is set explicitly
in points, which fixes the unreadable footer and tick labels.

    python3 replot_scaling_sweeps.py
"""
import csv
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "results", "scaling_sweeps_raw.csv")
OUT = os.path.join(HERE, "figures")

CB = {"quantum": "#0072B2", "classical": "#D55E00"}
CB_SEQ = ["#0072B2", "#009E73", "#D55E00", "#CC79A7"]

# The AAAI two-column text block is 7.0in wide; draw at that size so the
# \includegraphics scale factor is 1 and 8pt type prints as 8pt.
FIGSIZE = (7.0, 1.92)
BASE = 8.1

plt.rcParams.update({
    "font.size": BASE,
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "axes.titlesize": 8.1,
    "axes.labelsize": BASE,
    "xtick.labelsize": BASE - 0.5,
    "ytick.labelsize": BASE - 0.5,
    "legend.fontsize": 6.9,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "pdf.fonttype": 42,
    "savefig.dpi": 300,
})


def load():
    """matrices[(experiment, mode, profile)] -> (xs, array[trial, x])"""
    cells = defaultdict(lambda: defaultdict(dict))
    for r in csv.DictReader(open(RAW)):
        key = (r["experiment"], r["mode"], r["profile"])
        cells[key][int(r["trial"])][float(r["value"])] = float(r["total"])
    out = {}
    for key, trials in cells.items():
        xs = sorted(next(iter(trials.values())).keys())
        arr = np.array([[trials[t][x] for x in xs] for t in sorted(trials)])
        out[key] = (np.array(xs), arr)
    return out


def band(a):
    return (np.median(a, axis=0),
            np.quantile(a, 0.10, axis=0),
            np.quantile(a, 0.90, axis=0))


def draw(ax, x, a, color, marker, label, guide_exp=None, guide_label=None,
         show_runs=True, band_alpha=0.26):
    med, lo, hi = band(a)
    if show_runs:
        for row in a[:min(12, len(a))]:
            ax.plot(x, row, color=color, alpha=0.055, lw=0.6, zorder=1)
    ax.fill_between(x, lo, hi, color=color, alpha=band_alpha, lw=0, zorder=2)
    ax.plot(x, med, marker=marker, ls="-", color=color, lw=1.6, ms=3.6,
            label=label, zorder=3)
    if guide_exp is not None:
        xx = np.asarray(x, float)
        intercept = np.exp(np.mean(np.log(med) - guide_exp * np.log(xx)))
        ax.plot(x, intercept * xx ** guide_exp, "--", color=color, alpha=0.75,
                lw=1.0, label=guide_label, zorder=3)
    return med


def main():
    m = load()
    fig, axes = plt.subplots(1, 3, figsize=FIGSIZE)

    # (a) budget dependence
    ax = axes[0]
    xs, a = m[("budget", "quantum", "")]
    draw(ax, xs, a, CB["quantum"], "o", "quantum", 0.5,
         r"$\sqrt{Q_\sigma V_TT}$")
    xs, a = m[("budget", "classical", "")]
    draw(ax, xs, a, CB["classical"], "s", "classical", 1 / 3,
         r"$(KV_T)^{1/3}T^{2/3}$")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"variation budget $V_T$")
    ax.set_ylabel(r"dynamic regret $R(T)$")
    ax.set_title(r"(a) budget dependence")
    ax.legend(handlelength=1.3, borderpad=0.3, labelspacing=0.25,
              handletextpad=0.5, borderaxespad=0.3, frameon=False)

    # (b) arm dependence
    ax = axes[1]
    xs, a = m[("arms", "quantum", "")]
    draw(ax, xs, a, CB["quantum"], "o", "quantum", 0.5,
         r"$\sqrt{Q_\sigma V_TT}$")
    xs, a = m[("arms", "classical", "")]
    draw(ax, xs, a, CB["classical"], "s", "classical", 1 / 3,
         r"$(KV_T)^{1/3}T^{2/3}$")
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([str(int(v)) for v in xs])
    ax.set_xlabel(r"number of arms $K$")
    ax.set_title(r"(b) arm dependence")
    ax.legend(handlelength=1.3, borderpad=0.3, labelspacing=0.25,
              handletextpad=0.5, borderaxespad=0.3, frameon=False)

    # (c) coherence-window tradeoff
    ax = axes[2]
    budgets = sorted({float(k[2]) for k in m if k[0] == "window"})
    for i, b in enumerate(budgets):
        xs, a = m[("window", "quantum", f"{b:g}")]
        anorm = a / np.maximum(a.min(axis=1, keepdims=True), 1e-12)
        draw(ax, xs, anorm, CB_SEQ[i % len(CB_SEQ)], "o", rf"$V_T={b:g}$",
             show_runs=(i == 1), band_alpha=0.14)
    ax.axvline(1.0, color="0.35", ls="--", lw=1.0, label=r"predicted $w^\star$")
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs)
    ax.set_xticklabels([rf"${v:g}$" for v in xs])
    ax.set_xlabel(r"restart window $w/w^\star$")
    ax.set_ylabel("regret / per-run min.")
    ax.set_title(r"(c) coherence-window tradeoff")
    ax.legend(ncol=2, columnspacing=0.7, handlelength=1.2, borderpad=0.3,
              labelspacing=0.25, handletextpad=0.5, borderaxespad=0.3,
              frameon=True, facecolor="white", edgecolor="none", framealpha=1.0)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout(pad=0.25, w_pad=1.0)
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"scaling_sweeps.{ext}"))
    print("wrote", os.path.join(OUT, "scaling_sweeps.pdf"))


if __name__ == "__main__":
    main()
