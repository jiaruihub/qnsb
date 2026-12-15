"""The Figure 2 study (budget, arm and window sweeps), with its exact seeds.

``run_point`` reproduces the submitted ``run_scaling_sweeps._worker`` bit for
bit when called with default arguments.  Extra keyword arguments switch on the
camera-ready variants (finer ladder, no free initial estimate, other horizons,
other window multipliers, diagnostics).
"""

from __future__ import annotations

import numpy as np

from . import surrogate as S

SEED = 20260728
T_SUBMITTED = 1_000_000.0
SIGMA = 0.25
BUDGETS = (30.0, 60.0, 120.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0)
ARMS = (4, 8, 16, 32, 64, 128, 256, 512)
WINDOW_BUDGETS = (30.0, 100.0, 300.0, 1000.0)
WINDOW_RATIOS = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
K_BUDGET_SWEEP = 8
V_ARM_SWEEP = 100.0


def seeds(experiment, value, trial, profile=""):
    """Environment seed, estimator seed and amplitude multiplier of one run."""
    seed = SEED + 1_000_003 * trial + 7_919 * int(round(float(value) * 100))
    profile_id = int(round(float(profile))) if profile else 0
    gap_scale = float(
        np.random.default_rng(
            SEED + 104_729 * trial + 53_111 * int(round(float(value) * 100))
            + 8_191 * profile_id
        ).uniform(0.35, 1.00)
    )
    return seed, seed + 10_000_019, gap_scale


def point_parameters(experiment, value, profile=""):
    """(K, V_T, window multiplier or None) of a grid point."""
    if experiment == "budget":
        return K_BUDGET_SWEEP, float(value), None
    if experiment == "arms":
        return int(value), V_ARM_SWEEP, None
    if experiment == "window":
        return K_BUDGET_SWEEP, float(profile), float(value)
    raise ValueError(experiment)


def make_env(experiment, value, trial, profile="", T=T_SUBMITTED):
    K, V, _ = point_parameters(experiment, value, profile)
    seed, _, gap_scale = seeds(experiment, value, trial, profile)
    sigma = np.full(K, SIGMA)
    env = S.make_drift_uniform(int(T), K, sigma, V, np.random.default_rng(seed),
                               A_amp=0.15 + 0.20 * gap_scale)
    return env, gap_scale


def default_window_scale(mode):
    """Submitted choice: 2 w* for the quantum learner, 1 w_cl for the classical."""
    return 2.0 if mode == "quantum" else 1.0


def run_point(experiment, value, trial, profile="", mode="quantum", T=T_SUBMITTED,
              window_scale=None, timeline=False, delta=0.02, **kw):
    """One restart run on one Figure 2 instance.

    kw are passed to ``simulate_restart`` (ratio, Lcost, free_initial_estimate,
    diagnostics).  ``delta`` is the synthetic failure rate (submitted: 0.02).  With ``timeline`` the regret is the exact integral of the
    laid-out action sequence (``simulate_restart_timeline``).
    """
    K, V, wscale_point = point_parameters(experiment, value, profile)
    if window_scale is None:
        window_scale = wscale_point if wscale_point is not None else default_window_scale(mode)
    sigma = np.full(K, SIGMA)
    wstar = S.oracle_window(sigma, T, V, mode)
    w = float(np.clip(window_scale * wstar, 1.0, T))
    env, gap_scale = make_env(experiment, value, trial, profile, T)
    _, est_seed, _ = seeds(experiment, value, trial, profile)
    rng = np.random.default_rng(est_seed)
    if "free_initial_estimate" in kw and not kw["free_initial_estimate"]:
        kw.setdefault("commit_rng", np.random.default_rng(est_seed + 77))
    if timeline:
        out = S.simulate_restart_timeline(env, w, mode, rng, delta=delta, **kw)
    else:
        out = S.simulate_restart(env, w, mode, rng, delta=delta, **kw)
    out.update({
        "experiment": experiment, "value": float(value), "trial": int(trial),
        "profile": profile, "mode": mode, "T": float(T), "K": int(K),
        "target_V_T": float(V), "realized_V_T": float(env.V_T), "w": w,
        "wstar": wstar, "gap_scale": gap_scale,
    })
    return out


def jobs(ntrial, include_window=True):
    """Job tuples in the submitted order."""
    out = []
    for trial in range(ntrial):
        for value in BUDGETS:
            for mode in ("quantum", "classical"):
                out.append(("budget", value, trial, "", mode))
        for value in ARMS:
            for mode in ("quantum", "classical"):
                out.append(("arms", float(value), trial, "", mode))
        if include_window:
            for budget in WINDOW_BUDGETS:
                for value in WINDOW_RATIOS:
                    out.append(("window", value, trial, f"{budget:g}", "quantum"))
    return out
