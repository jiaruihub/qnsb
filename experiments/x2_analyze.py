"""Analyse X2: tuned baselines, paired comparison, break-even estimation cost.

Reads results/x2/x2_{dev,selected,test}[_family].csv and writes
results/x2/x2_summary[_family].md and figures/x2_baselines[_family].pdf.

* The best classical baseline at each grid point is chosen on the development
  paths (lowest mean regret at its selected window) among the methods that use
  actual rewards: se_restart, sw_ucb, d_ucb, rexp3.  Test paths are not used
  for any choice.
* Ratios are ratios of mean test regret, with 95% paired bootstrap intervals
  (paths resampled jointly across methods, 4000 resamples).
* Break-even cost c*: the estimation-cost multiplier at which the tuned quantum
  surrogate's mean test regret equals the best tuned classical baseline's,
  interpolated linearly in (log c, log regret) over c = 1, 2, ..., 128.
* Figure: (a, b) tuned regret of every method across the two sweeps; (c, d) the
  ratio of mean regret to the best tuned baseline for the quantum surrogate at
  c = 1, 8 and 128 and for the classical surrogate.  c* is reported in the
  summary table; certified amplitude estimation costs about 220-860 times the
  surrogate's charge (docs/EXPERIMENTS.md).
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
from qnsb import fig2  # noqa: E402
from qnsb import surrogate as S  # noqa: E402
from qnsb.surrogate import fit_slope  # noqa: E402

RES = os.path.join(ROOT, "results", "x2")
T_HORIZON = 1_000_000
REAL = ("se_restart", "sw_ucb", "d_ucb", "rexp3")
QCOSTS = (1, 2, 4, 8, 16, 32, 64, 128)
RATIO_METHODS = ("quantum_c1", "quantum_c8", "quantum_c128", "classical_sur")
NAMES = {"quantum_c1": "quantum surrogate", "classical_sur": "classical surrogate",
         "se_restart": "SE-restart", "sw_ucb": "SW-UCB", "d_ucb": "D-UCB", "rexp3": "Rexp3"}
SPEC = {  # colour, marker, line style: fixed slots
    "quantum_c1": (P.BLUE, "o", "-"),
    "classical_sur": (P.ORANGE, "s", "--"),
    "sw_ucb": (P.AQUA, "^", "-."),
    "d_ucb": (P.YELLOW, "D", ":"),
    "rexp3": (P.MAGENTA, "v", (0, (5, 1.5, 1, 1.5))),
    "se_restart": (P.GREEN, "P", (0, (1, 1))),
}


def _read(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("value", "mult", "regret", "seconds", "nominal", "dev_mean"):
            if k in r and r[k] != "":
                r[k] = float(r[k])
        for k in ("path", "window", "ndev"):
            if k in r and r[k] != "":
                r[k] = int(float(r[k]))
    return rows


def load(tag):
    sel = _read(os.path.join(RES, f"x2_selected{tag}.csv"))
    test = _read(os.path.join(RES, f"x2_test{tag}.csv"))
    dev_path = os.path.join(RES, f"x2_dev{tag}.csv")
    dev = _read(dev_path) if os.path.exists(dev_path) else []
    return sel, test, dev


def points(sel):
    pts = sorted({(r["experiment"], r["value"]) for r in sel},
                 key=lambda p: (p[0] != "budget", p[1]))
    return pts


def test_matrix(test, e, v, method, setting="tuned"):
    sub = sorted((r for r in test if r["experiment"] == e and r["value"] == v
                  and r["method"] == method and r["setting"] == setting),
                 key=lambda r: r["path"])
    return np.array([r["regret"] for r in sub]), [r["path"] for r in sub]


def best_classical(sel, e, v):
    cand = [r for r in sel if r["experiment"] == e and r["value"] == v and r["method"] in REAL]
    return min(cand, key=lambda r: r["dev_mean"])["method"]


def boot_ratio(a, b, rng, n=4000):
    idx = rng.integers(0, len(a), size=(n, len(a)))
    ratios = a[idx].mean(1) / b[idx].mean(1)
    return float(a.mean() / b.mean()), float(np.quantile(ratios, 0.025)), float(np.quantile(ratios, 0.975))


def break_even(qmeans, target):
    """c at which the quantum curve (c -> mean regret) crosses ``target``."""
    cs = np.array(QCOSTS, float)
    q = np.array([qmeans[c] for c in QCOSTS])
    if q[0] >= target:
        return float("nan"), "<1"
    if q[-1] < target:
        return float("inf"), f">{QCOSTS[-1]}"
    lc, lq = np.log(cs), np.log(q)
    for i in range(len(cs) - 1):
        if lq[i] < np.log(target) <= lq[i + 1]:
            t = (np.log(target) - lq[i]) / (lq[i + 1] - lq[i])
            c = float(np.exp(lc[i] + t * (lc[i + 1] - lc[i])))
            return c, f"{c:.1f}"
    return float("nan"), "n/a"


def per_path_slopes(test, e, method, setting="tuned"):
    vals = sorted({r["value"] for r in test if r["experiment"] == e})
    mats = [test_matrix(test, e, v, method, setting)[0] for v in vals]
    n = min(len(m) for m in mats)
    a = np.array([m[:n] for m in mats]).T
    per = np.array([fit_slope(vals, row)[0] for row in a])
    return float(np.median(per)), float(np.quantile(per, 0.025)), float(np.quantile(per, 0.975)), \
        fit_slope(vals, a.mean(0))[0]


def analyse(tag, family_label):
    sel, test, dev = load(tag)
    rng = np.random.default_rng(2026102903)
    pts = points(sel)
    out = []
    for e, v in pts:
        bc = best_classical(sel, e, v)
        q1, paths_q = test_matrix(test, e, v, "quantum_c1")
        b, paths_b = test_matrix(test, e, v, bc)
        assert paths_q == paths_b
        qmeans = {c: test_matrix(test, e, v, f"quantum_c{c}")[0].mean() for c in QCOSTS}
        ratio = boot_ratio(q1, b, rng)
        cstar, ctext = break_even(qmeans, b.mean())
        row = {"experiment": e, "value": v, "best": bc, "q1": q1.mean(), "best_mean": b.mean(),
               "ratio": ratio, "cstar": cstar, "ctext": ctext,
               "q1_fig2": test_matrix(test, e, v, "quantum_c1", "fig2")[0].mean(),
               "cl_sur": test_matrix(test, e, v, "classical_sur")[0].mean(),
               "npaths": len(q1)}
        for m in REAL + ("classical_sur",):
            row[m] = test_matrix(test, e, v, m)[0].mean()
            row[m + "_nominal"] = test_matrix(test, e, v, m, "nominal")[0].mean()
        row["q1_nominal"] = test_matrix(test, e, v, "quantum_c1", "nominal")[0].mean()
        row["ratios"] = {}
        for m in RATIO_METHODS:
            a, paths_a = test_matrix(test, e, v, m)
            assert paths_a == paths_b
            row["ratios"][m] = boot_ratio(a, b, rng)
        sm = {r["method"]: r for r in sel if r["experiment"] == e and r["value"] == v}
        row["mult"] = {m: sm[m]["mult"] for m in sm}
        row["window"] = {m: sm[m]["window"] for m in sm}
        out.append(row)

    lines = [f"# X2: tuned baselines under matched budgets ({family_label})", "",
             "Mean dynamic regret over the test paths (T = 1e6), each method at the window "
             "selected on 20 development paths.  `best` is the classical baseline on actual "
             "rewards with the lowest development regret.  Ratio = quantum surrogate (c = 1) "
             "/ best, with a 95% paired bootstrap interval.  c* = estimation-cost multiplier "
             "at which the tuned quantum surrogate matches the best baseline.", "",
             "| sweep | value | quantum (c=1) | best classical | its regret | ratio [95% CI] | c* | "
             "classical surrogate | SE-restart | SW-UCB | D-UCB | Rexp3 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in out:
        lo_hi = f"{r['ratio'][0]:.2f} [{r['ratio'][1]:.2f}, {r['ratio'][2]:.2f}]"
        lines.append(
            f"| {'V_T' if r['experiment'] == 'budget' else 'K'} | {r['value']:g} | {r['q1']:.0f} | "
            f"{NAMES[r['best']]} | {r['best_mean']:.0f} | {lo_hi} | {r['ctext']} | "
            f"{r['cl_sur']:.0f} | {r['se_restart']:.0f} | {r['sw_ucb']:.0f} | {r['d_ucb']:.0f} | "
            f"{r['rexp3']:.0f} |")
    lines += ["", "## Regret relative to the best tuned baseline", "",
              "Ratio of mean test regret to the best tuned classical baseline at each point, "
              "with 95% paired bootstrap intervals; each method at its own tuned window.", "",
              "| sweep | value | quantum c=1 | quantum c=8 | quantum c=128 | classical surrogate |",
              "|---|---|---|---|---|---|"]
    for r in out:
        cells = [f"{r['ratios'][m][0]:.2f} [{r['ratios'][m][1]:.2f}, {r['ratios'][m][2]:.2f}]"
                 for m in RATIO_METHODS]
        lines.append(f"| {'V_T' if r['experiment'] == 'budget' else 'K'} | {r['value']:g} | "
                     + " | ".join(cells) + " |")
    lines += ["", "## Nominal (theory-tuned) windows", "",
              "| sweep | value | quantum (w*) | quantum (2w*, Fig. 2) | classical surrogate | "
              "SE-restart | SW-UCB | D-UCB | Rexp3 |", "|---|---|---|---|---|---|---|---|---|"]
    for r in out:
        lines.append(
            f"| {'V_T' if r['experiment'] == 'budget' else 'K'} | {r['value']:g} | "
            f"{r['q1_nominal']:.0f} | {r['q1_fig2']:.0f} | {r['classical_sur_nominal']:.0f} | "
            f"{r['se_restart_nominal']:.0f} | {r['sw_ucb_nominal']:.0f} | "
            f"{r['d_ucb_nominal']:.0f} | {r['rexp3_nominal']:.0f} |")
    lines += ["", "## Selected window multipliers (times each method's nominal scale; "
              "T = never restart)", "",
              "| sweep | value | " + " | ".join(["quantum c=1", "quantum c=8", "quantum c=64",
                                                 "classical surrogate"] + [NAMES[m] for m in REAL]) + " |",
              "|---|---|" + "---|" * 8]
    for r in out:
        ms = ["quantum_c1", "quantum_c8", "quantum_c64", "classical_sur"] + list(REAL)
        lines.append(f"| {'V_T' if r['experiment'] == 'budget' else 'K'} | {r['value']:g} | "
                     + " | ".join("T" if r["window"][m] >= T_HORIZON else f"{r['mult'][m]:g}"
                                  for m in ms) + " |")
    lines += ["", "## Fitted slopes of tuned methods (median per-path slope [2.5th, 97.5th]; "
              "slope of the mean curve)", "",
              "| method | V_T sweep | K sweep |", "|---|---|---|"]
    for m in ("quantum_c1", "classical_sur") + REAL:
        cells = []
        for e in ("budget", "arms"):
            s = per_path_slopes(test, e, m)
            cells.append(f"{s[0]:.3f} [{s[1]:.3f}, {s[2]:.3f}]; mean curve {s[3]:.3f}")
        lines.append(f"| {NAMES.get(m, m)} | " + " | ".join(cells) + " |")
    if dev:
        tune = defaultdict(float)
        for r in dev:
            tune[r["method"]] += r["seconds"]
        run = defaultdict(float)
        for r in test:
            run[r["method"]] += r["seconds"]
        lines += ["", "## Compute (CPU seconds summed over runs)", "",
                  "| method | tuning (dev) | evaluation (test) |", "|---|---|---|"]
        for m in sorted(tune):
            lines.append(f"| {m} | {tune[m]:.0f} | {run[m]:.0f} |")
    text = "\n".join(lines) + "\n"
    with open(os.path.join(RES, f"x2_summary{tag}.md"), "w") as f:
        f.write(text)
    return out, text


RATIO_SPEC = (("quantum_c1", r"quantum, $c=1$", P.BLUE, "o", "-"),
              ("quantum_c8", r"quantum, $c=8$", P.BLUE_RAMP[2], "s", "--"),
              ("quantum_c128", r"quantum, $c=128$", P.BLUE_RAMP[3], "^", ":"),
              ("classical_sur", "classical surrogate", P.ORANGE, "D", "-."))


def _ratio_fmt():
    from matplotlib.ticker import FuncFormatter
    return FuncFormatter(lambda y, _: f"{y:g}" if y >= 1 else f"1/{1 / y:g}")


def _sweep_axis(ax, e, x):
    if e == "arms":
        ax.set_xscale("log", base=2)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{v:g}" if i % 2 == 0 else "" for i, v in enumerate(x)])
        ax.minorticks_off()
    else:
        ax.set_xscale("log")


def figure(out, tag, family_label):
    P.style()
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(P.FULL_WIDTH, 4.6),
                             gridspec_kw={"hspace": 0.62, "wspace": 0.26})
    sweeps = (("budget", r"variation budget $V_T$ ($K=8$)", r"$V_T$"),
              ("arms", r"number of arms $K$ ($V_T=100$)", r"$K$"))
    for col, (e, xlabel, short) in enumerate(sweeps):
        rows = [r for r in out if r["experiment"] == e]
        x = np.array([r["value"] for r in rows])
        ax = axes[0, col]
        for m, (c, mk, ls) in SPEC.items():
            y = np.array([r["q1"] if m == "quantum_c1" else r[m] for r in rows])
            main_line = m == "quantum_c1"
            ax.plot(x, y, color=c, marker=mk, ls=ls, label=NAMES[m], ms=4,
                    lw=1.8 if main_line else 1.2, zorder=4 if main_line else 3)
        if "_switch" in tag:   # every arm at 1/2 but a leader at 1/2 + gap
            ref = []
            for v in x:
                K, V, _ = fig2.point_parameters(e, float(v))
                ref.append(S.switching_gap(K, fig2.SIGMA, T_HORIZON, V) * T_HORIZON * (1 - 1 / K))
            ax.plot(x, ref, color=P.GRAY, ls=(0, (4, 2)), lw=1.0, zorder=1,
                    label="uniformly random play")
        _sweep_axis(ax, e, x)
        ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.set_title(f"({'ab'[col]}) tuned regret, {short} sweep", loc="left")

        ax = axes[1, col]
        for m, lab, c, mk, ls in RATIO_SPEC:
            v = np.array([r["ratios"][m] for r in rows])
            ax.errorbar(x, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=c,
                        marker=mk, ls=ls, ms=4, capsize=1.5, elinewidth=0.8, label=lab,
                        lw=1.8 if m == "quantum_c1" else 1.2, zorder=4 if m == "quantum_c1" else 3)
        ax.axhline(1.0, color=P.GRAY, lw=0.8, ls=":", zorder=1)
        _sweep_axis(ax, e, x)
        ax.set_yscale("log", base=2)
        ax.set_xlabel(xlabel)
        ax.set_title(f"({'cd'[col]}) relative to the best tuned baseline", loc="left")
    lo = min(min(r["ratios"][m][1] for m in RATIO_METHODS) for r in out)
    hi = max(max(r["ratios"][m][2] for m in RATIO_METHODS) for r in out)
    for ax in axes[1]:
        if hi / min(lo, 1.0) < 4.0:      # narrow range: a linear axis reads better
            ax.set_yscale("linear")
            pad = 0.08 * (hi - min(lo, 1.0))
            ax.set_ylim(min(lo, 1.0) - pad, hi + pad)
        else:
            ax.set_ylim(min(lo, 1.0) / 1.5, hi * 1.5)
            ax.yaxis.set_major_formatter(_ratio_fmt())
    axes[0, 0].set_ylabel("mean dynamic regret")
    axes[1, 0].set_ylabel("regret / best baseline's regret")
    h2, l2 = axes[1, 0].get_legend_handles_labels()
    fig.legend(h2, l2, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.0),
               handlelength=2.2, columnspacing=1.2, borderaxespad=0.0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(handles) if len(handles) <= 6 else 4,
               bbox_to_anchor=(0.5, 0.955),
               handlelength=2.2, columnspacing=1.0, borderaxespad=0.0)
    return P.save(fig, os.path.join(ROOT, "figures", f"x2_baselines{tag}.pdf"))


def main(family="leaderswap", quick=False):
    tag = ("" if family == "leaderswap" else f"_{family}") + ("_quick" if quick else "")
    label = {"leaderswap": "Figure 2's leader-swap family",
             "switch": "switching-leader family"}[family]
    out, text = analyse(tag, label)
    print(text)
    print("figure:", figure(out, tag, label))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="leaderswap", choices=("leaderswap", "switch"))
    ap.add_argument("--quick", action="store_true")
    main(**vars(ap.parse_args()))
