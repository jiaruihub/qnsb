"""Restart-elimination surrogate behind Figure 2, with refinement diagnostics.

This module ports the core of the submitted ``experiments/qnsb.py`` (kept
verbatim in ``legacy/experiments/qnsb.py``).  With default arguments every
function here reproduces the submitted numbers bit for bit; the test suite
checks this against ``legacy/experiments/results/scaling_sweeps_raw.csv``.

What the surrogate is.  An estimate of arm k at resolution eps is *charged*

    quantum  : ceil(max{1, sigma_k/eps}     * Lcost) rounds,
    classical: ceil(max{1, (sigma_k/eps)^2} * Lcost) rounds,

and its value is drawn as (block-start mean) + noise of size about eps/2,
clipped to +-eps, with a rare failure.  No quantum state is simulated.  Inside
each block the learner runs successive elimination on the *block-start* gaps;
dynamic regret is the learning term on those gaps plus the exact drift term
int (mu*_t - mu_{k*_B,t}) dt (Proposition 2's decomposition).
``simulate_restart_timeline`` instead lays the queries out in time and
integrates the exact moving-optimum regret of the realised action sequence.

Additions for the camera-ready (plan item X1), all off by default:

* ``ratio``: resolution ladder eps_{r+1} = eps_r / ratio (submitted: 2).
* ``free_initial_estimate``: the submitted code commits to the argmax of an
  initial estimate that no query paid for when a block is too short for even
  one level.  ``False`` commits to a uniformly random arm instead, which is
  what "play an arbitrary arm" means for a learner that has measured nothing.
* ``diagnostics``: per-block levels completed, why refinement stopped, final
  resolution, rounds spent committing, active-set size at commitment, and the
  gap of the committed arm.
"""

from __future__ import annotations

import numpy as np

# Stop reasons recorded per block.
STOP_SINGLE = 0     # one arm left
STOP_FLOOR = 1      # next resolution below the accuracy floor
STOP_BUDGET = 2     # next complete level does not fit in the block
STOP_MAXLEVEL = 3   # level cap reached (never binding in practice)
STOP_NAMES = ("single_arm", "floor", "budget", "max_levels")


# ----------------------------------------------------------------------------
# Estimator ledgers and the theory window
# ----------------------------------------------------------------------------
def est_cost(sigma, eps, L, mode):
    """Rounds charged by one resolution-eps estimate on each arm (array)."""
    p = 1.0 if mode == "quantum" else 2.0
    return np.ceil(np.maximum(1.0, (sigma / eps) ** p) * L)


def _rstat_law(sigma, w, mode):
    s1 = float(np.sum(sigma))
    s2 = float(np.sqrt(np.sum(sigma ** 2)))
    K = len(sigma)
    w = np.asarray(w, dtype=float)
    if mode == "quantum":
        return (K + s1) * np.ones_like(w)
    if mode == "rexp3":
        return np.sqrt(K * np.log(max(K, 2)) * np.maximum(w, 1.0))
    return s2 * np.sqrt(np.maximum(w, 1.0))


def oracle_window(sigma, T, V_T, mode):
    """Window minimising (T/w) R_stat(w) + V_T w on a 400-point log grid.

    quantum: sqrt((K+||sigma||_1) T / V_T); classical: (||sigma||_2 T/(2V_T))^(2/3).
    """
    ws = np.logspace(0.0, np.log10(max(T, 2.0)), 400)
    rstat = _rstat_law(sigma, ws, mode)
    pred = (T / ws) * rstat + max(V_T, 1e-12) * ws
    return float(np.clip(ws[int(np.argmin(pred))], 1.0, T))


# ----------------------------------------------------------------------------
# Environment: piecewise-linear means with exact interval integrals
# ----------------------------------------------------------------------------
class Environment:
    """Piecewise-linear mean trajectories mu_{k,t} on t in [0, T]."""

    def __init__(self, grid_t, mu, sigma, name="", opt_knots=None):
        """``opt_knots``: optional extra times containing every crossing of the
        upper envelope; when given, the pairwise crossing search is skipped."""
        self.grid_t = np.asarray(grid_t, dtype=float)
        self.mu = np.asarray(mu, dtype=float)
        self.sigma = np.asarray(sigma, dtype=float)
        self.K = self.mu.shape[1]
        self.T = float(self.grid_t[-1])
        self.name = name
        self.V_T = float(np.sum(np.max(np.abs(np.diff(self.mu, axis=0)), axis=1)))
        dt = np.diff(self.grid_t)
        self._strict_grid = bool(np.all(dt > 0))
        seg_arm = 0.5 * (self.mu[1:] + self.mu[:-1]) * dt[:, None]
        self.Ccum = np.vstack([np.zeros((1, self.K)), np.cumsum(seg_arm, axis=0)])
        if self._strict_grid and opt_knots is not None:
            self.opt_t = np.unique(np.concatenate([self.grid_t, np.asarray(opt_knots, float)]))
            ix = np.clip(np.searchsorted(self.grid_t, self.opt_t, side="right") - 1,
                         0, len(self.grid_t) - 2)
            h = (self.opt_t - self.grid_t[ix]) / (self.grid_t[ix + 1] - self.grid_t[ix])
            vals = self.mu[ix] + (self.mu[ix + 1] - self.mu[ix]) * h[:, None]
            self.opt_mu = vals.max(axis=1)
            seg_opt = 0.5 * (self.opt_mu[1:] + self.opt_mu[:-1]) * np.diff(self.opt_t)
            self.Mcum = np.concatenate([[0.0], np.cumsum(seg_opt)])
        elif self._strict_grid:
            unique_mu = np.unique(self.mu.T, axis=0)
            knots = [self.grid_t]
            for i in range(len(unique_mu)):
                for j in range(i + 1, len(unique_mu)):
                    d0 = unique_mu[i, :-1] - unique_mu[j, :-1]
                    d1 = unique_mu[i, 1:] - unique_mu[j, 1:]
                    den = d1 - d0
                    mask = np.abs(den) > 1e-15
                    frac = np.zeros_like(den)
                    frac[mask] = -d0[mask] / den[mask]
                    inside = mask & (frac > 1e-12) & (frac < 1.0 - 1e-12)
                    if np.any(inside):
                        knots.append(self.grid_t[:-1][inside] + frac[inside] * dt[inside])
            self.opt_t = np.unique(np.concatenate(knots))
            opt_values = np.vstack(
                [np.interp(self.opt_t, self.grid_t, self.mu[:, k]) for k in range(self.K)]
            )
            self.opt_mu = opt_values.max(axis=0)
            opt_dt = np.diff(self.opt_t)
            seg_opt = 0.5 * (self.opt_mu[1:] + self.opt_mu[:-1]) * opt_dt
            self.Mcum = np.concatenate([[0.0], np.cumsum(seg_opt)])
        else:
            self.opt_t = self.grid_t
            self.opt_mu = self.mu.max(axis=1)
            seg_opt = 0.5 * (self.opt_mu[1:] + self.opt_mu[:-1]) * dt
            self.Mcum = np.concatenate([[0.0], np.cumsum(seg_opt)])

    def mu_at(self, t):
        t = np.atleast_1d(np.asarray(t, dtype=float))
        out = np.empty((t.shape[0], self.K))
        for k in range(self.K):
            out[:, k] = np.interp(t, self.grid_t, self.mu[:, k])
        return out

    def _cum_arms_at(self, t):
        t = np.atleast_1d(np.asarray(t, dtype=float))
        if self._strict_grid:
            tc = np.clip(t, self.grid_t[0], self.grid_t[-1])
            ix = np.searchsorted(self.grid_t, tc, side="right") - 1
            ix = np.clip(ix, 0, len(self.grid_t) - 2)
            h = tc - self.grid_t[ix]
            seglen = self.grid_t[ix + 1] - self.grid_t[ix]
            slope = (self.mu[ix + 1] - self.mu[ix]) / seglen[:, None]
            return self.Ccum[ix] + self.mu[ix] * h[:, None] + 0.5 * slope * h[:, None] ** 2
        out = np.empty((t.shape[0], self.K))
        for k in range(self.K):
            out[:, k] = np.interp(t, self.grid_t, self.Ccum[:, k])
        return out

    def cum_arm(self, k, t):
        """Cumulative integral of arm k[i] up to time t[i] (vectorised, strict grid)."""
        k = np.asarray(k, dtype=np.int64)
        t = np.asarray(t, dtype=float)
        tc = np.clip(t, self.grid_t[0], self.grid_t[-1])
        ix = np.searchsorted(self.grid_t, tc, side="right") - 1
        ix = np.clip(ix, 0, len(self.grid_t) - 2)
        h = tc - self.grid_t[ix]
        seglen = self.grid_t[ix + 1] - self.grid_t[ix]
        m0 = self.mu[ix, k]
        slope = (self.mu[ix + 1, k] - m0) / seglen
        return self.Ccum[ix, k] + m0 * h + 0.5 * slope * h ** 2

    def _cum_opt_at(self, t):
        t = np.atleast_1d(np.asarray(t, dtype=float))
        if self._strict_grid:
            tc = np.clip(t, self.opt_t[0], self.opt_t[-1])
            ix = np.searchsorted(self.opt_t, tc, side="right") - 1
            ix = np.clip(ix, 0, len(self.opt_t) - 2)
            h = tc - self.opt_t[ix]
            seglen = self.opt_t[ix + 1] - self.opt_t[ix]
            slope = (self.opt_mu[ix + 1] - self.opt_mu[ix]) / seglen
            return self.Mcum[ix] + self.opt_mu[ix] * h + 0.5 * slope * h ** 2
        return np.interp(t, self.opt_t, self.Mcum)

    def drift_regret(self, t0, t1, kref):
        """Exact A_b = int_{t0}^{t1} (mu*_t - mu_{kref,t}) dt for each block."""
        opt = self._cum_opt_at(t1) - self._cum_opt_at(t0)
        ca1 = self._cum_arms_at(t1)
        ca0 = self._cum_arms_at(t0)
        arm = np.take_along_axis(ca1 - ca0, kref[:, None], axis=1)[:, 0]
        return np.maximum(opt - arm, 0.0)

    def play_regret(self, k, t0, t1):
        """Exact int_{t0}^{t1} (mu*_t - mu_{k,t}) dt, vectorised over segments."""
        opt = self._cum_opt_at(t1) - self._cum_opt_at(t0)
        arm = self.cum_arm(k, t1) - self.cum_arm(k, t0)
        return np.maximum(opt - arm, 0.0)


def make_drift_uniform(T, K, sigma, V_T, rng, A_amp=0.4):
    """Leader swap: arms 0 and 1 follow antiphase triangle waves of amplitude
    A_amp around 1/2; arms 2..K-1 stay at 1/2 - A_amp/2.  Nodes sit at the
    peaks and at the crossings, so the moving optimum is integrated exactly."""
    P = float(np.clip(4.0 * A_amp * T / max(V_T, 1e-9), 4.0, 2.0 * T))
    n_half = max(2, int(round(2.0 * T / P)))
    peak_t = np.linspace(0.0, T, n_half + 1)
    peak_s = np.where(np.arange(n_half + 1) % 2 == 0, 1.0, -1.0)
    if rng.random() < 0.5:
        peak_s = -peak_s
    grid_t = np.empty(2 * n_half + 1)
    s = np.empty(2 * n_half + 1)
    grid_t[0::2] = peak_t
    grid_t[1::2] = 0.5 * (peak_t[:-1] + peak_t[1:])
    s[0::2] = peak_s
    s[1::2] = 0.0
    mu = np.full((2 * n_half + 1, K), 0.5 - 0.5 * A_amp)
    mu[:, 0] = 0.5 + A_amp * s
    mu[:, 1] = 0.5 - A_amp * s
    return Environment(grid_t, np.clip(mu, 0.02, 0.98), sigma, "drift_uniform")


def switching_gap(K, sigma, T, V_T):
    """Gap of the classical worst case at (K, T, V_T): K (sigma/gap)^2 samples,
    the cost of finding a gap-sized leader classically, equal one segment
    gap * T / V_T, so gap = (K sigma^2 V_T / T)^(1/3)."""
    return float((K * sigma ** 2 * V_T / T) ** (1.0 / 3.0))


def make_switching(T, K, sigma, V_T, rng, gap=None):
    """Switching leader (the construction behind the classical lower bound of
    Besbes, Gur and Zeevi 2014): every arm has mean 1/2 except a leader at
    1/2 + gap; every gap * T / V_T rounds the lead passes to a uniformly random
    other arm through a one-round linear ramp.  Realised V_T = switches * gap."""
    sig = float(np.max(sigma))
    gap = switching_gap(K, sig, T, V_T) if gap is None else float(gap)
    seg = gap * T / max(V_T, 1e-12)
    if seg <= 2.0:
        raise ValueError("segments shorter than two rounds")
    starts = seg * np.arange(1, int(np.floor((T - 2.0) / seg)) + 1)
    n = len(starts)
    lead = np.empty(n + 1, dtype=np.int64)
    lead[0] = rng.integers(K)
    for i in range(1, n + 1):
        lead[i] = (lead[i - 1] + rng.integers(1, K)) % K
    grid_t = np.empty(2 * n + 2)
    grid_t[0] = 0.0
    grid_t[1:-1:2] = starts
    grid_t[2:-1:2] = starts + 1.0
    grid_t[-1] = T
    mu = np.full((2 * n + 2, K), 0.5)
    rows = np.arange(2 * n + 2)
    seg_of_row = np.concatenate([[0], np.repeat(np.arange(n), 2) + np.tile([0, 1], n), [n]])
    mu[rows, lead[seg_of_row]] = 0.5 + gap
    env = Environment(grid_t, mu, np.asarray(sigma, float), "switching",
                      opt_knots=starts + 0.5)
    env.gap = gap
    return env


# ----------------------------------------------------------------------------
# Vectorised restart-elimination: learning regret per block
# ----------------------------------------------------------------------------
def learning_regret_blocks(gaps, sigma, w, mode, rng, delta=0.02, Lcost=3.0,
                           noise="gauss", ratio=2.0, free_initial_estimate=True,
                           commit_rng=None, diagnostics=False, schedule=False):
    """Learning regret of successive elimination in every block at once.

    gaps : (B, K) block-start gaps to the block-start best arm.
    Returns ``reg`` (B,), or ``(reg, diag)`` when ``diagnostics`` is true, or
    ``(reg, diag, sched)`` when ``schedule`` is also true; ``sched`` lists the
    executed levels as (query mask (B,K), per-arm cost (K,)) for the timeline.
    Defaults reproduce the submitted implementation exactly.
    """
    B, K = gaps.shape
    s1 = float(np.sum(sigma))
    if mode == "quantum":
        floor = (K + s1) * Lcost / w
    else:
        floor = np.sqrt(float(np.sum(sigma ** 2)) * Lcost / max(w, 1e-9))
    floor = float(np.clip(floor, 1e-6, 0.5))

    active = np.ones((B, K), dtype=bool)
    used = np.zeros(B)
    reg = np.zeros(B)
    mu_rel = -gaps
    muhat = mu_rel + np.clip(rng.normal(0.0, 0.25, size=(B, K)), -0.5, 0.5)

    eps = 0.5
    level = 0
    if ratio == 2.0:
        maxlevels = int(np.ceil(np.log2(max(0.5 / floor, 2.0)))) + 2
    else:
        maxlevels = int(np.ceil(np.log(max(0.5 / floor, 2.0)) / np.log(ratio))) + 2
    delta_per = delta / max(K * maxlevels, 1)

    track = diagnostics or schedule
    if track:
        levels_done = np.zeros(B, dtype=np.int64)
        reason = np.full(B, -1, dtype=np.int64)
        final_eps = np.full(B, np.nan)
        query_reg = np.zeros(B)
        sched = []

    while eps >= floor and level <= maxlevels:
        cost_k = est_cost(sigma, eps, Lcost, mode)
        level_cost = (active * cost_k[None, :]).sum(axis=1)
        can_run = used + level_cost <= w
        q = active & can_run[:, None]
        if track:
            single = (active.sum(axis=1) == 1) & (reason < 0)
            reason[single] = STOP_SINGLE
            newly_blocked = (~can_run) & (reason < 0)
            reason[newly_blocked] = STOP_BUDGET
        if not np.any(q):
            break
        used = used + (q * cost_k[None, :]).sum(axis=1)
        step = (q * cost_k[None, :] * gaps).sum(axis=1)
        reg = reg + step
        if track:
            ran = q.any(axis=1)
            levels_done += ran & (reason != STOP_SINGLE)
            final_eps = np.where(ran & (reason != STOP_SINGLE), eps, final_eps)
            query_reg += step
            if schedule:
                sched.append((q.copy(), cost_k.copy()))
        if noise == "uniform":
            nz = rng.uniform(-eps, eps, size=(B, K))
        else:
            nz = np.clip(rng.normal(0.0, eps / 2.0, size=(B, K)), -eps, eps)
        proposed = mu_rel + nz
        fail = rng.random((B, K)) < delta_per
        proposed = np.where(fail, rng.uniform(-1.0, 1.0, size=(B, K)), proposed)
        muhat = np.where(q, proposed, muhat)
        scored = np.where(active, muhat, -np.inf)
        leader = scored.max(axis=1, keepdims=True)
        elim = q & (scored + eps < leader - eps)
        active = active & ~elim
        eps = eps / ratio
        level += 1

    rem = np.clip(w - used, 0.0, None)
    committed = np.argmax(np.where(active, muhat, -np.inf), axis=1)
    if not free_initial_estimate:
        # A block that executed no level has measured nothing: play a uniformly
        # random arm.  A separate stream keeps the main draws unchanged.
        crng = commit_rng if commit_rng is not None else np.random.default_rng(0)
        none = used <= 0
        if np.any(none):
            committed = committed.copy()
            committed[none] = crng.integers(0, K, size=int(none.sum()))
    surv_gap = gaps[np.arange(B), committed]
    reg = reg + rem * surv_gap
    if not track:
        return reg

    if track:
        # A block that became single-armed in the last executed level is
        # labelled here; the others stopped at the floor or the level cap.
        reason[(active.sum(axis=1) == 1) & (reason < 0)] = STOP_SINGLE
        if level > maxlevels:
            reason[reason < 0] = STOP_MAXLEVEL
        reason[reason < 0] = STOP_FLOOR
        diag = {
            "levels": levels_done,
            "reason": reason,
            "final_eps": final_eps,
            "used": used,
            "commit_rounds": rem,
            "n_active": active.sum(axis=1),
            "committed": committed,
            "committed_gap": surv_gap,
            "query_regret": query_reg,
            "commit_regret": rem * surv_gap,
            "floor": floor,
        }
        if schedule:
            return reg, diag, sched
        return reg, diag


# ----------------------------------------------------------------------------
# Full restart runs
# ----------------------------------------------------------------------------
def _blocks(ta, tb, w):
    t0 = np.arange(ta, tb, w)
    t1 = np.minimum(t0 + w, tb)
    return t0, t1


def simulate_restart(env, w, mode, rng, delta=0.02, Lcost=1.0, noise="gauss",
                     ratio=2.0, free_initial_estimate=True, commit_rng=None,
                     diagnostics=False):
    """Dynamic regret of restart-elimination with block length w (micro model).

    Returns {"total", "learning", "drift"} and, with ``diagnostics``, a
    "diag" entry of per-block arrays.  ``Lcost`` defaults to 1: the submitted
    Figure 2 runner calls ``qnsb.simulate_restart`` without ``Lcost``, whose
    default (1.0) overrides ``learning_regret_blocks``' own default of 3.0, so
    an estimate is charged ceil(max{1, sigma/eps}) quantum rounds.
    """
    w = float(max(w, 1.0))
    t0, t1 = _blocks(0.0, env.T, w)
    if t0.size == 0:
        out = {"total": 0.0, "learning": 0.0, "drift": 0.0}
        return out
    wblk = t1 - t0
    mu0 = env.mu_at(t0)
    kref = np.argmax(mu0, axis=1)
    gaps = np.maximum(mu0[np.arange(len(t0)), kref][:, None] - mu0, 0.0)
    res = learning_regret_blocks(gaps, env.sigma, w, mode, rng, delta, Lcost, noise,
                                 ratio=ratio, free_initial_estimate=free_initial_estimate,
                                 commit_rng=commit_rng, diagnostics=diagnostics)
    if diagnostics:
        Bl, diag = res
    else:
        Bl = res
    Bl = Bl * (wblk / w)
    A = env.drift_regret(t0, t1, kref)
    out = {"total": float(A.sum() + Bl.sum()), "learning": float(Bl.sum()),
           "drift": float(A.sum())}
    if diagnostics:
        diag["block_len"] = wblk
        out["diag"] = diag
    return out


def simulate_restart_timeline(env, w, mode, rng, delta=0.02, Lcost=1.0,
                              noise="gauss", ratio=2.0, free_initial_estimate=True,
                              commit_rng=None):
    """Same learner, but the queries are laid out in time and regret is the
    exact moving-optimum integral of the realised action sequence.

    Inside a block, level r queries the active arms in index order, each for
    its charged rounds, then the block's remaining rounds play the committed
    arm.  Decisions are those of ``learning_regret_blocks`` (block-start gaps
    and synthetic estimates); only the regret accounting changes.  Returns
    the timeline total next to the decomposition total of the same run.
    """
    w = float(max(w, 1.0))
    t0, t1 = _blocks(0.0, env.T, w)
    B = len(t0)
    wblk = t1 - t0
    mu0 = env.mu_at(t0)
    kref = np.argmax(mu0, axis=1)
    gaps = np.maximum(mu0[np.arange(B), kref][:, None] - mu0, 0.0)
    reg_dec, diag, sched = learning_regret_blocks(
        gaps, env.sigma, w, mode, rng, delta, Lcost, noise, ratio=ratio,
        free_initial_estimate=free_initial_estimate, commit_rng=commit_rng,
        diagnostics=True, schedule=True)
    K = env.K
    cursor = t0.copy()
    total = 0.0
    for q, cost_k in sched:
        # Segment start times: cumulative cost of earlier queried arms in the block.
        seg = q * cost_k[None, :]
        starts = cursor[:, None] + np.cumsum(seg, axis=1) - seg
        ends = starts + seg
        # Clip to the block end (the last block can be shorter than w).
        ends = np.minimum(ends, t1[:, None])
        starts = np.minimum(starts, t1[:, None])
        bi, ki = np.nonzero(q)
        if bi.size:
            total += float(env.play_regret(ki, starts[bi, ki], ends[bi, ki]).sum())
        cursor = np.minimum(cursor + seg.sum(axis=1), t1)
    commit = diag["committed"]
    total += float(env.play_regret(commit, cursor, t1).sum())
    dec_total = float(env.drift_regret(t0, t1, kref).sum() + (reg_dec * (wblk / w)).sum())
    return {"total": total, "decomposition_total": dec_total, "diag": diag}


def fit_slope(x, y):
    """Least-squares slope and intercept in log-log space."""
    lx, ly = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    A = np.vstack([lx, np.ones_like(lx)]).T
    sol, *_ = np.linalg.lstsq(A, ly, rcond=None)
    return float(sol[0]), float(sol[1])
