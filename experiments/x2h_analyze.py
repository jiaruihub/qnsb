"""Analyse the X2 horizon sweep (experiments/x2_horizon.py).

Reads results/x2h/x2h_{selected,test.partial}.csv and writes
results/x2h/x2h_summary.md, figures/x2h_horizon.pdf (three panels, for the
appendix) and figures/x2h_horizon_main.pdf (the two regret panels at column
width, used in an earlier draft). Figure 2(d) uses fig2_camera_ready.py.

* Normaliser: the exact regret of uniform random play on the same path.
* Best classical method at each (T, V_T, K): the lowest development regret at
  its selected window among the classical surrogate and the four methods on
  actual rewards (test paths are not used for any choice).
* Ratios of mean test regret with 95% paired bootstrap intervals (4000
  resamples of the test paths, jointly across methods).
* Break-even cost c*: the estimation-cost multiplier at which the tuned quantum
  surrogate's mean test regret equals the best classical method's,
  interpolated in (log c, log regret) over c = 1, 2, ..., 1024.
* Horizon slope: least-squares slope of log(regret / uniform) against log T,
  with a bootstrap interval (paths resampled within each T).

    python experiments/x2h_analyze.py [--smoke]
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from qnsb import plotting as P  # noqa: E402
import x2_analyze as X2A  # noqa: E402
import x2_horizon as X2H  # noqa: E402

CLASSICAL = ("classical_sur",) + X2A.REAL
SHOWN = ("quantum_c1", "classical_sur", "se_restart", "sw_ucb", "d_ucb", "rexp3")


def load(smoke=False):
    out = X2H.OUT + ("_smoke" if smoke else "")
    test = X2H._read(os.path.join(out, "x2h_test.partial.csv"))
    with open(os.path.join(out, "x2h_selected.csv"), newline="") as f:
        sel = list(csv.DictReader(f))
    for r in sel:
        r["T"] = int(float(r["T"]))
        r["V"] = float(r["V"])
        r["K"] = int(float(r["K"]))
        r["dev_mean"] = float(r["dev_mean"])
        r["window"] = int(float(r["window"]))
    return test, sel, out


def matrix(test, T, V, K, method, setting="tuned"):
    sub = sorted((r for r in test if r["T"] == T and r["V"] == V and r["K"] == K
                  and r["method"] == method and r["setting"] == setting),
                 key=lambda r: r["path"])
    return np.array([r["regret"] for r in sub]), [r["path"] for r in sub]


def best_classical(sel, T, V, K):
    cand = [r for r in sel if r["T"] == T and r["V"] == V and r["K"] == K
            and r["method"] in CLASSICAL]
    return min(cand, key=lambda r: r["dev_mean"])["method"]


def break_even(qmeans, target):
    cs = np.array(X2H.QCOSTS, float)
    q = np.array([qmeans[c] for c in X2H.QCOSTS])
    if q[0] >= target:
        return float("nan"), "<1"
    if q[-1] < target:
        return float("inf"), f">{X2H.QCOSTS[-1]}"
    lc, lq = np.log(cs), np.log(q)
    for i in range(len(cs) - 1):
        if lq[i] < np.log(target) <= lq[i + 1]:
            t = (np.log(target) - lq[i]) / (lq[i + 1] - lq[i])
            c = float(np.exp(lc[i] + t * (lc[i + 1] - lc[i])))
            return c, f"{c:.1f}"
    # not monotone: first crossing from below
    return float("nan"), "n/a"


def analyse(test, sel):
    rng = np.random.default_rng(2026120603)
    grid = sorted({(r["T"], r["V"], r["K"]) for r in sel})
    rows = []
    for T, V, K in grid:
        uni, paths = matrix(test, T, V, K, "uniform", "exact")
        if len(uni) == 0:
            continue
        bc = best_classical(sel, T, V, K)
        q, pq = matrix(test, T, V, K, "quantum_c1")
        b, pb = matrix(test, T, V, K, bc)
        assert pq == pb == paths
        row = {"T": T, "V": V, "K": K, "n": len(paths), "best": bc,
               "uniform": float(uni.mean())}
        for m in SHOWN:
            a, pa = matrix(test, T, V, K, m)
            assert pa == paths
            row[m] = float(a.mean())
            row[m + "_rel"] = float((a / uni).mean())
        row["ratio"] = X2A.boot_ratio(q, b, rng)
        qmeans = {c: matrix(test, T, V, K, f"quantum_c{c}")[0].mean() for c in X2H.QCOSTS}
        row["cstar"], row["cstar_text"] = break_even(qmeans, b.mean())
        rows.append(row)
    return rows


def horizon_slope(test, V, K, method, rng, nboot=2000):
    Ts = sorted({r["T"] for r in test if r["V"] == V and r["K"] == K})
    rel = []
    for T in Ts:
        uni, _ = matrix(test, T, V, K, "uniform", "exact")
        a, _ = matrix(test, T, V, K, method)
        rel.append(a / uni)
    if len(Ts) < 2:
        return float("nan"), float("nan"), float("nan")
    lx = np.log(Ts)
    est = np.polyfit(lx, np.log([r.mean() for r in rel]), 1)[0]
    boots = []
    for _ in range(nboot):
        ys = [np.log(r[rng.integers(0, len(r), len(r))].mean()) for r in rel]
        boots.append(np.polyfit(lx, ys, 1)[0])
    return float(est), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def summary(rows, test, out):
    rng = np.random.default_rng(2026120604)
    L = ["# X2, horizon sweep: tuned methods on the switching-leader family", "",
         "Mean test regret relative to uniform random play on the same paths (1 = no "
         "learning), every method at the window selected on 20 development paths.  "
         "Ratio = quantum surrogate (c = 1) / best classical method (chosen on the "
         "development paths among the classical surrogate and the four methods on "
         "actual rewards), with a 95% paired bootstrap interval.  c* = estimation-cost "
         "multiplier at which the tuned quantum surrogate matches that method.", ""]
    head = ("| T | V_T | K | paths | " + " | ".join(X2A.NAMES[m] for m in SHOWN)
            + " | best classical | ratio [95% CI] | c* |")
    L += [head, "|" + "---|" * (head.count("|") - 1)]
    for r in rows:
        cells = " | ".join(f"{r[m + '_rel']:.3f}" for m in SHOWN)
        lo, hi = r["ratio"][1], r["ratio"][2]
        L.append(f"| {r['T']:.0e} | {r['V']:g} | {r['K']} | {r['n']} | {cells} | "
                 f"{X2A.NAMES[r['best']]} | {r['ratio'][0]:.2f} [{lo:.2f}, {hi:.2f}] | "
                 f"{r['cstar_text']} |")
    L += ["", "## Horizon slopes", "",
          "Slope of log(regret / uniform play) against log T (0: a constant fraction of "
          "random play; the rates predict 0 for every classical method on this family and "
          "a negative slope, -1/6 asymptotically, for the quantum learner).", "",
          "| V_T | K | " + " | ".join(X2A.NAMES[m] for m in SHOWN) + " |",
          "|---|---|" + "---|" * len(SHOWN)]
    for V, K in sorted({(r["V"], r["K"]) for r in rows}):
        cells = []
        for m in SHOWN:
            s, lo, hi = horizon_slope(test, V, K, m, rng)
            cells.append(f"{s:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        L.append(f"| {V:g} | {K} | " + " | ".join(cells) + " |")
    text = "\n".join(L) + "\n"
    with open(os.path.join(out, "x2h_summary.md"), "w") as f:
        f.write(text)
    return text


def figure(rows, path, cstar_panel=True, width=P.FULL_WIDTH, height=2.4, ncol=len(SHOWN)):
    """One panel per (V_T, K): regret relative to random play against T.  With
    cstar_panel, a last panel shows the break-even cost multiplier (appendix
    version); without it the regret panels share their y-axis (main text)."""
    P.style()
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter
    pts = sorted({(r["V"], r["K"]) for r in rows})
    fig, axes = plt.subplots(1, len(pts) + int(cstar_panel), figsize=(width, height),
                             sharey=not cstar_panel,
                             gridspec_kw={"wspace": 0.32 if cstar_panel else 0.1})
    for ax, (V, K), tag in zip(axes, pts, "abcd"):
        sub = sorted((r for r in rows if r["V"] == V and r["K"] == K), key=lambda r: r["T"])
        Ts = [r["T"] for r in sub]
        for m in SHOWN:
            col, mk, ls = X2A.SPEC[m]
            ax.plot(Ts, [r[m + "_rel"] for r in sub], color=col, marker=mk, ls=ls, ms=3.5,
                    label=X2A.NAMES[m])
        ax.set_xscale("log")
        ax.set_xticks(Ts)  # label every horizon, not only some decades
        ax.set_yscale("log")
        ax.set_ylim(0.1, 1.25)
        ax.set_yticks([0.1, 0.2, 0.5, 1.0])
        ax.set_yticklabels(["0.1", "0.2", "0.5", "1"])
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("horizon $T$")
        ax.set_title(rf"({tag}) $V_T={V:g}$, $K={K}$", loc="left")
    axes[0].set_ylabel("regret / random play")
    if cstar_panel:
        # break-even cost multiplier
        ax = axes[-1]
        for (V, K), col, mk in zip(pts, (P.BLUE_RAMP[3], P.BLUE_RAMP[1]), ("o", "s")):
            sub = sorted((r for r in rows if r["V"] == V and r["K"] == K), key=lambda r: r["T"])
            xs = [r["T"] for r in sub if np.isfinite(r["cstar"])]
            ys = [r["cstar"] for r in sub if np.isfinite(r["cstar"])]
            ax.plot(xs, ys, color=col, marker=mk, ms=3.5, label=rf"$V_T={V:g}$")
        ax.set_xscale("log")
        ax.set_xticks(sorted({r["T"] for r in rows}))
        ax.set_yscale("log")
        # finite c* is at least 1 (below 1 it is reported as "<1" and not drawn)
        top = 1.3 * max([r["cstar"] for r in rows if np.isfinite(r["cstar"])] or [1.0])
        ax.set_ylim(1, top)
        ax.set_yticks([v for v in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000) if v <= top])
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xlabel("horizon $T$")
        ax.set_ylabel(r"$c^\star$")
        ax.set_title(r"(%s) break-even estimation cost" % "abcd"[len(pts)], loc="left")
        ax.legend(loc="upper left", fontsize=7)
    else:
        for ax in axes[1:]:
            ax.tick_params(labelleft=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=ncol, bbox_to_anchor=(0.5, -0.04),
               frameon=False, handlelength=2.2 if ncol == len(SHOWN) else 1.8,
               columnspacing=1.2 if ncol == len(SHOWN) else 0.9)
    P.save(fig, path)
    plt.close(fig)


def main(smoke=False):
    test, sel, out = load(smoke)
    rows = analyse(test, sel)
    print(summary(rows, test, out))
    figdir = out if smoke else os.path.join(ROOT, "figures")
    figure(rows, os.path.join(figdir, "x2h_horizon.pdf"))
    figure(rows, os.path.join(figdir, "x2h_horizon_main.pdf"), cstar_panel=False,
           width=P.COLUMN_WIDTH, height=2.2, ncol=3)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    main(**vars(ap.parse_args()))
