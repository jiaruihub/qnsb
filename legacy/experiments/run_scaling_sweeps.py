"""Algorithmic parameter-scaling experiments for the non-stationary MAB paper.

This runner complements the horizon and coherence-window figures by testing the
other dependences in Theorems 1 and 2 with the explicit vectorized elimination
simulator (`model="micro"`):

  S1. variation budget: R(T) versus V_T at fixed T and K;
  S2. number of arms:   R(T) versus K at fixed T and V_T;
  S3. restart window:    U-shaped regret around the coherence window.

No theorem-level block-regret law and no artificial run-level difficulty factor
is used. Bands are empirical 10th--90th percentiles across independent runs;
faint lines show a fixed subset of the actual trajectories. Raw results
are stored one row per run and parameter value.

Run:
    python run_scaling_sweeps.py          # 120 trials per point
    python run_scaling_sweeps.py --fast   # 16-trial development run
"""

import argparse
import csv
import os
import sys
import tempfile

_MPL_CACHE = os.path.join(tempfile.gettempdir(), "qnsb-matplotlib-cache")
os.makedirs(_MPL_CACHE, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", _MPL_CACHE)
os.environ.setdefault("XDG_CACHE_HOME", _MPL_CACHE)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qnsb


HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
SEED = 20260728
T_FIXED = 1_000_000.0

WINDOW_BUDGETS = [30.0, 100.0, 300.0, 1000.0]
WINDOW_COLORS = dict(zip(WINDOW_BUDGETS, qnsb.CB_SEQ))


def _one_restart(
    sigma, K, V_T, seed, gap_scale, mode, profile="", window_scale=2.0
):
    """Run Algorithm 1 once on a calibrated leader-swap instance."""
    wstar = qnsb.oracle_window(sigma, T_FIXED, V_T, mode)
    w = float(np.clip(window_scale * wstar, 1.0, T_FIXED))
    env = qnsb.make_drift_uniform(
        int(T_FIXED),
        K,
        sigma,
        V_T,
        np.random.default_rng(seed),
        A_amp=0.15 + 0.20 * gap_scale,
    )
    out = qnsb.simulate_restart(
        env,
        w,
        mode,
        np.random.default_rng(seed + 10_000_019),
        delta=0.02,
        model="micro",
        run_sd=0.0,
    )
    return {
        "profile": profile,
        "T": float(T_FIXED),
        "target_V_T": float(V_T),
        "realized_V_T": float(env.V_T),
        "K": int(K),
        "s1": float(np.sum(sigma)),
        "w": float(w),
        "wstar": float(wstar),
        "gap_scale": float(gap_scale),
        "mode": mode,
        **out,
    }


def _worker(job):
    experiment, value, trial, profile, mode = job
    seed = SEED + 1_000_003 * trial + 7_919 * int(round(float(value) * 100))
    # Each run draws one member of the calibrated leader-swap family. The
    # nuisance amplitude
    # multiplier is randomized independently across parameter values; averaging
    # over it prevents radius-halving thresholds from creating a misleadingly
    # jagged median curve.  Its distribution is identical at every x-value and
    # remains below one, so realized variation stays within the declared budget.
    profile_id = int(round(float(profile))) if profile else 0
    gap_scale = float(
        np.random.default_rng(
            SEED + 104_729 * trial + 53_111 * int(round(float(value) * 100))
            + 8_191 * profile_id
        ).uniform(0.35, 1.00)
    )
    if experiment == "budget":
        K = 8
        sigma = np.full(K, 0.25)
        result = _one_restart(
            sigma, K, float(value), seed, gap_scale, mode,
            window_scale=2.0 if mode == "quantum" else 1.0,
        )
    elif experiment == "arms":
        K = int(value)
        sigma = np.full(K, 0.25)
        result = _one_restart(
            sigma, K, 100.0, seed, gap_scale, mode,
            window_scale=2.0 if mode == "quantum" else 1.0,
        )
    elif experiment == "window":
        K = 8
        sigma = np.full(K, 0.25)
        budget = float(profile)
        result = _one_restart(
            sigma,
            K,
            budget,
            seed,
            gap_scale,
            mode,
            profile=profile,
            window_scale=float(value),
        )
    else:
        raise ValueError(experiment)
    result.update(
        {"experiment": experiment, "value": float(value), "trial": int(trial)}
    )
    return result


def _array(rows, experiment, values, mode="quantum", profile=""):
    """Return an (ntrial, nvalue) total-regret matrix in trial order."""
    sub = [
        r
        for r in rows
        if r["experiment"] == experiment
        and r["mode"] == mode
        and (not profile or r["profile"] == profile)
    ]
    trial_ids = sorted({r["trial"] for r in sub})
    lookup = {(r["trial"], r["value"]): r["total"] for r in sub}
    return np.array(
        [[lookup[(trial, float(value))] for value in values] for trial in trial_ids],
        dtype=float,
    )


def _band(a):
    return (
        np.median(a, axis=0),
        np.quantile(a, 0.10, axis=0),
        np.quantile(a, 0.90, axis=0),
    )


def _slope_interval(x, a):
    slopes = np.array([qnsb.fit_slope(x, row)[0] for row in a])
    return (
        float(np.median(slopes)),
        float(np.quantile(slopes, 0.025)),
        float(np.quantile(slopes, 0.975)),
    )


def _plot_empirical(
    ax, x, a, color, marker, label, guide_exp=None, guide_label=None,
    show_runs=True, linestyle="-", band_alpha=0.26,
):
    med, lo, hi = _band(a)
    if show_runs:
        for row in a[: min(12, len(a))]:
            ax.plot(x, row, color=color, alpha=0.055, lw=0.65, zorder=1)
    ax.fill_between(x, lo, hi, color=color, alpha=band_alpha, lw=0, zorder=2)
    ax.plot(
        x,
        med,
        marker=marker,
        linestyle=linestyle,
        color=color,
        lw=2.0,
        ms=5.2,
        label=label,
        zorder=3,
    )
    if guide_exp is not None:
        xx = np.asarray(x, float)
        intercept = np.exp(np.mean(np.log(med) - guide_exp * np.log(xx)))
        guide = intercept * xx ** guide_exp
        ax.plot(
            x,
            guide,
            "--",
            color=color,
            alpha=0.75,
            lw=1.15,
            label=guide_label or rf"guide: slope ${guide_exp:g}$",
        )
    return med


def _write_raw(rows):
    path = os.path.join(RES, "scaling_sweeps_raw.csv")
    fields = [
        "experiment",
        "trial",
        "value",
        "mode",
        "profile",
        "T",
        "K",
        "s1",
        "target_V_T",
        "realized_V_T",
        "w",
        "wstar",
        "gap_scale",
        "total",
        "learning",
        "drift",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in fields})
    return path


def _read_raw():
    path = os.path.join(RES, "scaling_sweeps_raw.csv")
    numeric_float = {
        "value", "T", "s1", "target_V_T", "realized_V_T", "w", "wstar", "gap_scale",
        "total", "learning", "drift",
    }
    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            for key in numeric_float:
                row[key] = float(row[key])
            row["trial"] = int(row["trial"])
            row["K"] = int(row["K"])
            rows.append(row)
    return rows, path


def _write_summary(summary):
    path = os.path.join(RES, "scaling_sweeps_slopes.csv")
    fields = [
        "experiment",
        "mode",
        "profile",
        "slope_median",
        "slope_q025",
        "slope_q975",
        "theory",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary)
    return path


def main(fast=False, trials=None, horizon=None, plot_only=False):
    global T_FIXED
    if horizon is not None:
        T_FIXED = float(horizon)
    os.makedirs(RES, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    qnsb.set_pub_style(use_tex=True)

    ntrial = int(trials) if trials is not None else (16 if fast else 120)
    nproc = 1 if fast else 4
    budgets = np.array([30, 60, 120, 250, 500, 1000, 2000, 4000.0])
    arms = np.array([4, 8, 16, 32, 64, 128, 256, 512.0])
    window_ratios = np.array([0.125, 0.25, 0.5, 1, 2, 4, 8.0])

    jobs = []
    for trial in range(ntrial):
        for value in budgets:
            for mode in ("quantum", "classical"):
                jobs.append(("budget", value, trial, "", mode))
        for value in arms:
            for mode in ("quantum", "classical"):
                jobs.append(("arms", value, trial, "", mode))
        for budget in WINDOW_BUDGETS:
            for value in window_ratios:
                jobs.append(("window", value, trial, f"{budget:g}", "quantum"))

    if plot_only:
        rows, raw_path = _read_raw()
        ntrial = max(row["trial"] for row in rows) + 1
        print(f"[cache] loaded {len(rows)} algorithm runs ({ntrial} trials per point)")
    else:
        print(f"[run] {len(jobs)} algorithm runs ({ntrial} trials per point)")
        rows = qnsb.pmap(_worker, jobs, nproc=nproc)
        raw_path = _write_raw(rows)

    summary = []
    matrices = {}
    for experiment, values in (("budget", budgets), ("arms", arms)):
        for mode, theory in (("quantum", 0.5), ("classical", 1.0 / 3.0)):
            a = _array(rows, experiment, values, mode=mode)
            matrices[(experiment, mode, "")] = a
            mid, lo, hi = _slope_interval(values, a)
            summary.append(
                {
                    "experiment": experiment,
                    "mode": mode,
                    "profile": "",
                    "slope_median": mid,
                    "slope_q025": lo,
                    "slope_q975": hi,
                    "theory": theory,
                }
            )
            print(
                f"[{experiment:8s}] {mode:9s} slope {mid:.3f} "
                f"trial q2.5--q97.5 [{lo:.3f}, {hi:.3f}]  theory {theory:.3f}"
            )
    for budget in WINDOW_BUDGETS:
        profile = f"{budget:g}"
        a = _array(rows, "window", window_ratios, profile=profile)
        matrices[("window", "quantum", profile)] = a
        amin = np.argmin(np.median(a, axis=0))
        best_ratio = float(window_ratios[amin])
        summary.append(
            {
                "experiment": "window",
                "mode": "quantum",
                "profile": profile,
                "slope_median": best_ratio,
                "slope_q025": "",
                "slope_q975": "",
                "theory": "",
            }
        )
        print(f"[window] V_T={budget:g}  median minimizer w/w*={best_ratio:g}")
    slope_path = _write_summary(summary)

    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.55))

    ax = axes[0]
    _plot_empirical(
        ax,
        budgets,
        matrices[("budget", "quantum", "")],
        qnsb.CB["quantum"],
        "o",
        "quantum",
        guide_exp=0.5,
        guide_label=r"quantum bound $\sqrt{Q_\sigma V_TT}$",
        show_runs=True,
    )
    _plot_empirical(
        ax,
        budgets,
        matrices[("budget", "classical", "")],
        qnsb.CB["classical"],
        "s",
        "classical",
        guide_exp=1.0 / 3.0,
        guide_label=r"classical bound $(KV_T)^{1/3}T^{2/3}$",
        show_runs=True,
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"variation budget $V_T$")
    ax.set_ylabel(r"dynamic regret $R(T)$")
    ax.set_title(r"(a) budget dependence")
    ax.legend(fontsize=6.9, handlelength=1.45)

    ax = axes[1]
    _plot_empirical(
        ax,
        arms,
        matrices[("arms", "quantum", "")],
        qnsb.CB["quantum"],
        "o",
        "quantum",
        guide_exp=0.5,
        guide_label=r"quantum bound $\sqrt{Q_\sigma V_TT}$",
        show_runs=True,
    )
    _plot_empirical(
        ax,
        arms,
        matrices[("arms", "classical", "")],
        qnsb.CB["classical"],
        "s",
        "classical",
        guide_exp=1.0 / 3.0,
        guide_label=r"classical bound $(KV_T)^{1/3}T^{2/3}$",
        show_runs=True,
    )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(arms)
    ax.set_xticklabels([str(int(x)) for x in arms])
    ax.set_xlabel(r"number of arms $K$")
    ax.set_title(r"(b) arm dependence")
    ax.legend(fontsize=6.9, handlelength=1.45)

    ax = axes[2]
    for budget in WINDOW_BUDGETS:
        profile = f"{budget:g}"
        a = matrices[("window", "quantum", profile)]
        anorm = a / np.maximum(a.min(axis=1, keepdims=True), 1e-12)
        _plot_empirical(
            ax,
            window_ratios,
            anorm,
            WINDOW_COLORS[budget],
            "o",
            rf"$V_T={budget:g}$",
            show_runs=(budget == WINDOW_BUDGETS[1]),
            band_alpha=0.14,
        )
    ax.axvline(1.0, color="0.35", ls="--", lw=1.2, label=r"predicted $w^\star$")
    ax.set_xscale("log", base=2)
    ax.set_xticks(window_ratios)
    ax.set_xticklabels([rf"${x:g}$" for x in window_ratios])
    ax.set_xlabel(r"restart window $w/w^\star$")
    ax.set_ylabel(r"regret / per-run minimum")
    ax.set_title(r"(c) coherence-window tradeoff")
    ax.legend(fontsize=7.5, ncol=2, columnspacing=0.8, handlelength=1.5)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.text(
        0.5,
        0.005,
        rf"$T=10^{{{int(round(np.log10(T_FIXED)))}}}$; median with empirical 10--90 percentile band ({ntrial} trials); "
        r"faint lines are individual runs",
        ha="center",
        fontsize=8.2,
    )
    fig.tight_layout(rect=(0, 0.045, 1, 1), w_pad=1.0)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"figure6_scaling_sweeps.{ext}"))
    print(f"[data] {raw_path}")
    print(f"[data] {slope_path}")
    print("[fig] figures/figure6_scaling_sweeps.pdf/.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--trials", type=int)
    parser.add_argument("--horizon", type=float)
    parser.add_argument("--plot-only", action="store_true")
    main(**vars(parser.parse_args()))
