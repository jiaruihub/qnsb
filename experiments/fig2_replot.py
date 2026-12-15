"""Redraw Figure 2 from the submitted runs, meeting the Author Kit (X5).

Same data and design as legacy/experiments/replot_scaling_sweeps.py (medians,
10-90 percentile bands, faint individual runs, slope guides), but:
* all text is 9 pt at the printed width of 7.0 in;
* text is converted to outlines (no embedded fonts);
* panel (c) tells its four budgets apart by marker and line style, and orders
  them on a one-hue ramp, so the figure reads in grayscale.

``--accounting exact`` plots panels (a) and (b) with the exact moving-optimum
regret of the same runs (results/checks/accounting.csv) instead of the
submitted decomposition totals.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from qnsb import plotting as P  # noqa: E402

RAW = os.path.join(ROOT, "legacy", "experiments", "results", "scaling_sweeps_raw.csv")
EXACT = os.path.join(ROOT, "results", "checks", "accounting.csv")


def load(accounting="submitted"):
    cells = defaultdict(lambda: defaultdict(dict))
    with open(RAW, newline="") as f:
        for r in csv.DictReader(f):
            key = (r["experiment"], r["mode"], r["profile"])
            cells[key][int(r["trial"])][float(r["value"])] = float(r["total"])
    if accounting == "exact":
        with open(EXACT, newline="") as f:
            for r in csv.DictReader(f):
                key = (r["experiment"], r["mode"], "")
                cells[key][int(r["trial"])][float(r["value"])] = float(r["timeline"])
    out = {}
    for key, trials in cells.items():
        xs = sorted(next(iter(trials.values())).keys())
        out[key] = (np.array(xs), np.array([[trials[t][x] for x in xs] for t in sorted(trials)]))
    return out


def draw(ax, x, a, color, marker, ls, label, show_runs=True, band_alpha=0.22):
    med = np.median(a, axis=0)
    lo, hi = np.quantile(a, 0.10, axis=0), np.quantile(a, 0.90, axis=0)
    if show_runs:
        for row in a[:12]:
            ax.plot(x, row, color=color, alpha=0.07, lw=0.5, zorder=1)
    ax.fill_between(x, lo, hi, color=color, alpha=band_alpha, lw=0, zorder=2)
    ax.plot(x, med, marker=marker, ls=ls, color=color, lw=1.5, ms=4.2, label=label, zorder=3)
    return med


def guide(ax, x, med, exp, color, label):
    x = np.asarray(x, float)
    c = np.exp(np.mean(np.log(med) - exp * np.log(x)))
    ax.plot(x, c * x ** exp, ls=(0, (1.2, 1.6)), color=color, lw=1.1, label=label, zorder=3)


def panels_abc(axes, m, compact=False, classical_guide=True):
    """Draw panels (a)-(c) on three axes from ``load``'s cells.  Returns the
    handles and labels of panel (a)'s legend.  ``compact`` (narrower panels):
    no legend in (a), the caller places it; shorter legend handles in (c).
    ``classical_guide=False`` leaves the slope-1/3 guide out of (a) and (b): on
    this family the classical fits are finite-horizon slopes, not the minimax
    exponent (docs/RESULTS.md, X1).  The legend still lists the guide, for a
    caller that draws it in another panel."""
    for ax, exp, xlabel in ((axes[0], "budget", r"variation budget $V_T$"),
                            (axes[1], "arms", r"number of arms $K$")):
        xs, a = m[(exp, "quantum", "")]
        mq = draw(ax, xs, a, P.BLUE, "o", "-", "quantum")
        guide(ax, xs, mq, 0.5, P.BLUE, r"slope $1/2$")
        xs, a = m[(exp, "classical", "")]
        mc = draw(ax, xs, a, P.ORANGE, "s", "--", "classical")
        if classical_guide:
            guide(ax, xs, mc, 1 / 3, P.ORANGE, r"slope $1/3$")
        ax.set_yscale("log")
        if exp == "arms":
            ax.set_xscale("log", base=2)
            ax.set_xticks(xs)
            ax.set_xticklabels([str(int(v)) if i % 2 == 0 else "" for i, v in enumerate(xs)])
            ax.minorticks_off()
        else:
            ax.set_xscale("log")
        ax.set_xlabel(xlabel)
    axes[0].set_ylabel(r"dynamic regret $R(T)$")
    axes[0].set_title("(a) budget dependence", loc="left")
    axes[1].set_title("(b) arm dependence", loc="left")
    h, lab = axes[0].get_legend_handles_labels()
    if not classical_guide:
        from matplotlib.lines import Line2D
        h.append(Line2D([], [], ls=(0, (1.2, 1.6)), color=P.ORANGE, lw=1.1))
        lab.append(r"slope $1/3$")
    order = [lab.index(s) for s in ("quantum", r"slope $1/2$", "classical", r"slope $1/3$")]
    legend_a = ([h[i] for i in order], [lab[i] for i in order])
    if not compact:
        axes[0].legend(*legend_a, loc="lower right",
                       ncol=1, handlelength=2.0, borderaxespad=0.1, labelspacing=0.2)

    ax = axes[2]
    budgets = sorted({float(k[2]) for k in m if k[0] == "window"})
    for i, b in enumerate(budgets):
        xs, a = m[("window", "quantum", f"{b:g}")]
        anorm = a / np.maximum(a.min(axis=1, keepdims=True), 1e-12)
        draw(ax, xs, anorm, P.BLUE_RAMP[i], P.MARKERS[i], P.LINESTYLES[i],
             rf"${b:g}$" if compact else rf"$V_T={b:g}$", show_runs=False, band_alpha=0.10)
    ax.axvline(1.0, color=P.GRAY, ls=":", lw=1.0)
    ax.text(*((0.9, 0.93, r"$w^\star$") if compact else (1.1, 0.5, r"$w^\star$")),
            transform=ax.get_xaxis_transform(), va="center", ha="right" if compact else "left",
            color=P.GRAY)
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs)
    ax.set_xticklabels([r"$\frac{1}{8}$", r"$\frac{1}{4}$", r"$\frac{1}{2}$", "1", "2", "4", "8"])
    ax.minorticks_off()
    ax.set_xlabel(r"restart window $w/w^\star$")
    ax.set_ylabel("regret / per-run minimum")
    ax.set_title("(c) coherence window", loc="left")
    ax.legend(loc="upper right", ncol=1, handlelength=1.3 if compact else 2.0,
              borderaxespad=0.1, labelspacing=0.2, handletextpad=0.5 if compact else 0.8,
              title=r"$V_T$" if compact else None)
    top = max(np.median(m[("window", "quantum", f"{b:g}")][1]
                        / m[("window", "quantum", f"{b:g}")][1].min(axis=1, keepdims=True),
                        axis=0).max() for b in budgets)
    ax.set_ylim(0.9, top * 1.08)
    return legend_a


def main(accounting="submitted"):
    P.style()
    import matplotlib.pyplot as plt
    m = load(accounting)
    fig, axes = plt.subplots(1, 3, figsize=(P.FULL_WIDTH, 2.3),
                             gridspec_kw={"wspace": 0.36})
    panels_abc(axes, m)
    name = "fig2_scaling_sweeps" + ("_exact" if accounting == "exact" else "")
    return P.save(fig, os.path.join(ROOT, "figures", name + ".pdf"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--accounting", choices=("submitted", "exact"), default="submitted")
    print(main(**vars(ap.parse_args())))
