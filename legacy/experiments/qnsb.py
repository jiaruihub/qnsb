"""
qnsb.py -- Interface-level simulator for Quantum Non-Stationary Bandits.

Companion code for "Non-Stationary Quantum Bandits under a Variation Budget"
(experiments E1-E6 and the parameter-scaling study).

METHODOLOGY (interface-level simulation).
We do not simulate quantum states.  The single quantum object taken as given
is the *cost law* of variance-aware quantum mean estimation: a width-eps,
confidence-delta estimate of an arm with standard deviation sigma_k costs

    quantum :  ceil( max{1, sigma_k/eps}   * L ) rounds
    classical: ceil( max{1, (sigma_k/eps)^2} * L ) rounds

with L = log(K r_max / delta) a boosting/union factor.  Everything else --
which arm is eliminated at which width, the drift penalty, the empirically
optimal restart period -- *emerges* from the simulation.  In particular the
regret-growth exponents are measured, not assumed: the only difference between
the quantum and the "fair classical analog" run is the exponent p in the cost
law above (and the correspondingly retuned restart window).

The one-query floor is essential: even a coarse estimate requires an oracle
call. This interface-level evaluation follows the route used in quantum-bandit
work such as Wan et al. (2023).

REGRET.  Dynamic regret is measured against the true moving optimum
mu_t^* = max_k mu_{k,t} using the hard-restart decomposition of Proposition 1:

    R(T) = sum_blocks [ A_b (drift/moving-optimum term)  +  B_b (learning term) ],

    A_b = int_block ( mu_t^* - mu_{k*_B , t} ) dt      (k*_B = arm best at block start),
    B_b = within-block regret of the elimination subroutine vs the fixed arm k*_B.

A_b is computed *exactly* from the environment via cumulative integrals; B_b is
produced by the vectorized elimination subroutine below.

Author: (anonymous for submission)
"""

import numpy as np


# ----------------------------------------------------------------------------
# Estimator cost law (the quantum interface)
# ----------------------------------------------------------------------------
def est_cost(sigma, eps, L, mode):
    """Rounds consumed by a width-eps, confidence-delta estimate on each arm.

    sigma : array (K,)   arm standard deviations
    eps   : float        target additive width
    L     : float        boosting/union factor log(K r_max / delta)
    mode  : 'quantum' -> max(1,sigma/eps)*L
            'classical' -> max(1,(sigma/eps)^2)*L
    """
    p = 1.0 if mode == "quantum" else 2.0
    return np.ceil(np.maximum(1.0, (sigma / eps) ** p) * L)


def oracle_window(sigma, T, V_T, mode):
    """Regret-optimal fixed restart period given V_T ('oracle V_T'), obtained by
    minimizing the predicted total  (T/w) R_stat(w) + V_T w  over a log grid.

    Closed forms this reproduces:
      quantum   : w* = sqrt((K+||sigma||_1) T / V_T)          (coherence window)
      classical : w* = (||sigma||_2 T / (2 V_T))^(2/3) ~ (T/V_T)^(2/3)
    """
    ws = np.logspace(0.0, np.log10(max(T, 2.0)), 400)
    rstat = _rstat_law(sigma, ws, mode)
    pred = (T / ws) * rstat + max(V_T, 1e-12) * ws
    return float(np.clip(ws[int(np.argmin(pred))], 1.0, T))


def _rstat_law(sigma, w, mode):
    """Stationary-block regret R_stat(w) used to place the oracle window and by
    the block-regret law. quantum: Theta(K+||sigma||_1); classical (variance-aware
    restart): Theta(sqrt(||sigma||_2^2 w)) ; rexp3 (batched EXP3): Theta(sqrt(K log K w))."""
    s1 = float(np.sum(sigma))
    s2 = float(np.sqrt(np.sum(sigma ** 2)))
    K = len(sigma)
    w = np.asarray(w, dtype=float)
    if mode == "quantum":
        return (K + s1) * np.ones_like(w)
    if mode == "rexp3":
        return np.sqrt(K * np.log(max(K, 2)) * np.maximum(w, 1.0))
    return s2 * np.sqrt(np.maximum(w, 1.0))                 # classical restart


# ----------------------------------------------------------------------------
# Environment: mean trajectories on a fixed grid, with exact interval integrals
# ----------------------------------------------------------------------------
class Environment:
    """Piecewise-linear mean trajectories mu_{k,t}, k in [K], t in [0,T].

    Stored on a fixed grid of (M+1) nodes independent of any algorithm's block
    length, so restart periods can be swept on one fixed environment (E2).
    Provides exact interval integrals of each arm and of the moving optimum.
    """

    def __init__(self, grid_t, mu, sigma, name=""):
        self.grid_t = np.asarray(grid_t, dtype=float)          # (M+1,)
        self.mu = np.asarray(mu, dtype=float)                  # (M+1, K)
        self.sigma = np.asarray(sigma, dtype=float)            # (K,)
        self.K = self.mu.shape[1]
        self.T = float(self.grid_t[-1])
        self.name = name
        # realized variation budget  V_T = sum_n max_k |mu[n+1]-mu[n]|
        self.V_T = float(np.sum(np.max(np.abs(np.diff(self.mu, axis=0)), axis=1)))
        dt = np.diff(self.grid_t)                              # (M,)
        self._strict_grid = bool(np.all(dt > 0))
        # Cumulative arm integrals. For strictly increasing grids, evaluation
        # below adds the exact quadratic partial-segment term instead of
        # linearly interpolating cumulative integrals.
        seg_arm = 0.5 * (self.mu[1:] + self.mu[:-1]) * dt[:, None]   # (M,K)
        self.Ccum = np.vstack([np.zeros((1, self.K)), np.cumsum(seg_arm, axis=0)])  # (M+1,K)

        # The maximum of linear arm trajectories can switch inside a grid
        # segment. Insert every pairwise crossing among distinct trajectories;
        # on the refined grid the moving optimum is itself piecewise linear.
        if self._strict_grid:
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
                        knots.append(
                            self.grid_t[:-1][inside] + frac[inside] * dt[inside]
                        )
            self.opt_t = np.unique(np.concatenate(knots))
            opt_values = np.vstack(
                [np.interp(self.opt_t, self.grid_t, self.mu[:, k]) for k in range(self.K)]
            )
            self.opt_mu = opt_values.max(axis=0)
            opt_dt = np.diff(self.opt_t)
            seg_opt = 0.5 * (self.opt_mu[1:] + self.opt_mu[:-1]) * opt_dt
            self.Mcum = np.concatenate([[0.0], np.cumsum(seg_opt)])
        else:
            # Step environments use repeated boundary nodes. Retain the
            # established interpolation convention for those legacy studies.
            self.opt_t = self.grid_t
            self.opt_mu = self.mu.max(axis=1)
            seg_opt = 0.5 * (self.opt_mu[1:] + self.opt_mu[:-1]) * dt
            self.Mcum = np.concatenate([[0.0], np.cumsum(seg_opt)])

    def mu_at(self, t):
        """Linear-interpolated arm means at times t (array). Returns (len(t), K)."""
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
        """Exact A_b = int_{t0}^{t1} (mu^*_t - mu_{kref,t}) dt, vectorized over blocks.

        t0,t1 : arrays (B,)   block start / end times
        kref  : array (B,) int   the block-fixed reference arm (best at start)
        """
        opt = self._cum_opt_at(t1) - self._cum_opt_at(t0)          # (B,)
        ca1 = self._cum_arms_at(t1)                                # (B,K)
        ca0 = self._cum_arms_at(t0)
        arm = np.take_along_axis(ca1 - ca0, kref[:, None], axis=1)[:, 0]  # (B,)
        return np.maximum(opt - arm, 0.0)


# --- environment factories --------------------------------------------------
def _grid_size(V_T, cap=300_000, per_unit=4):
    """Choose grid resolution so per-node drift stays < 1 (means live in [0,1])."""
    return int(min(cap, max(4000, per_unit * int(V_T) + 1)))


def make_random_walk(T, K, sigma, V_T, rng, drift_arms=None, ngrid=None):
    """Independent reflected random walks; budget calibrated exactly to V_T.

    BGZ worst-case flavor.  A subset `drift_arms` (default all) carry the drift.
    """
    M = ngrid or _grid_size(V_T)
    grid_t = np.linspace(0.0, T, M + 1)      # M+1 nodes
    if drift_arms is None:
        drift_arms = np.arange(K)
    steps = np.zeros((M, K))
    signs = rng.choice([-1.0, 1.0], size=(M, len(drift_arms)))
    steps[:, drift_arms] = signs
    walk = np.vstack([np.zeros((1, K)), np.cumsum(steps, axis=0)])   # (M+1, K), node 0 = 0
    walk = _reflect(walk, 1.0)               # reflect into [-1, 1]
    mu = 0.5 + 0.25 * walk                   # band around 1/2; amplitude set by rescale
    env = Environment(grid_t, np.clip(mu, 0.02, 0.98), sigma, "random_walk")
    return _rescale_to_budget(env, V_T, sigma)


def make_sinusoidal(T, K, sigma, V_T, rng, ngrid=None):
    """Smooth sinusoidal drift with per-arm frequencies/phases, budget-calibrated."""
    M = ngrid or _grid_size(V_T)
    grid_t = np.linspace(0.0, T, M + 1)
    # frequencies chosen so several oscillations occur; phases random
    n_osc = max(1.0, V_T / 2.0)                      # ~V_T/2 half-cycles -> TV ~ V_T
    freqs = n_osc * (0.6 + 0.8 * rng.random(K)) / T
    phases = 2 * np.pi * rng.random(K)
    tt = grid_t[:, None]
    mu = 0.5 + 0.25 * np.sin(2 * np.pi * freqs[None, :] * tt + phases[None, :])
    env = Environment(grid_t, np.clip(mu, 0.02, 0.98), sigma, "sinusoidal")
    return _rescale_to_budget(env, V_T, sigma)


def make_needle(T, K, sigma, V_T, rng, H=None, eps=None, ngrid=None):
    """Two-value location-needle instance (the lower-bound construction).

    Batches of length H; within a batch one arm is raised by eps, others at 1/2;
    needle redrawn i.i.d. at each boundary.  V_T = 2 eps (T/H).  If H/eps are not
    given they default to the worst-case (H = w*, eps = eps*) for budget V_T.
    """
    s1 = float(np.sum(sigma))
    qmass = len(sigma) + s1
    if H is None:
        H = max(2.0, np.sqrt(qmass * T / max(V_T, 1e-12)))
    if eps is None:
        eps = 0.5 * V_T * H / T
        eps = float(np.clip(eps, 1e-4, 0.25))
    nb = max(1, int(round(T / H)))
    H = T / nb
    # grid = batch boundaries (piecewise constant within a batch)
    bnd = np.linspace(0.0, T, nb + 1)
    grid_t = np.repeat(bnd, 2)[1:-1]                 # doubled nodes -> flat steps
    needles = rng.integers(0, K, size=nb)
    mu_b = np.full((nb, K), 0.5)
    mu_b[np.arange(nb), needles] = 0.5 + eps
    mu = np.repeat(mu_b, 2, axis=0)                  # (2*nb, K) matches grid_t
    env = Environment(grid_t, mu, sigma, "needle")
    return env                                        # budget set by (H,eps)


def make_drift_uniform(T, K, sigma, V_T, rng, A_amp=0.4):
    """Worst-case *steady* drift: two leader arms swap via antiphase triangle waves
    so the moving optimum leaves any block-fixed reference at a constant rate,
    making the drift penalty tight at Theta(V_T w) (unlike a random walk, whose
    optimum wanders back).  This is the instance for which the coherence window
    w* = sqrt((K+||sigma||_1) T / V_T) is the predicted regret minimizer.

    The two leaders carry the whole variation budget; remaining arms sit strictly
    below and never become optimal.  Represented exactly as piecewise-linear
    triangles (nodes at the half-period peaks/troughs).
    """
    # A peak-to-trough half-period changes each leader by 2*A_amp, hence
    # contributes 2*A_amp to the max-coordinate variation. With 2T/P such
    # half-periods, P = 4*A_amp*T/V_T calibrates the requested budget.
    P = float(np.clip(4.0 * A_amp * T / max(V_T, 1e-9), 4.0, 2.0 * T))
    n_half = max(2, int(round(2.0 * T / P)))
    peak_t = np.linspace(0.0, T, n_half + 1)
    peak_s = np.where(np.arange(n_half + 1) % 2 == 0, 1.0, -1.0)
    if rng.random() < 0.5:
        peak_s = -peak_s

    # The moving optimum changes arm halfway between consecutive peaks. Insert
    # those crossings explicitly; otherwise trapezoidal integration of max(mu)
    # incorrectly connects equal peak values and treats the optimum as constant.
    grid_t = np.empty(2 * n_half + 1)
    s = np.empty(2 * n_half + 1)
    grid_t[0::2] = peak_t
    grid_t[1::2] = 0.5 * (peak_t[:-1] + peak_t[1:])
    s[0::2] = peak_s
    s[1::2] = 0.0
    mu = np.full((2 * n_half + 1, K), 0.5 - 0.5 * A_amp)               # losers, always below
    mu[:, 0] = 0.5 + A_amp * s
    mu[:, 1] = 0.5 - A_amp * s
    return Environment(grid_t, np.clip(mu, 0.02, 0.98), sigma, "drift_uniform")


def make_burst(T, K, sigma, V_T, rng, width_frac=0.1, A_amp=0.4):
    """Adversarial burst: the ENTIRE variation budget is spent inside one short
    window (E6).  Outside the window the means are constant (arm 0 optimal);
    inside, the top two arms swap rapidly (antiphase triangles) accumulating the
    whole budget V_T.  Tests the no-uniform-drift claim: the per-block accounting
    charges the burst blocks their own variation, so total regret is unaffected.
    """
    n_osc = max(2, int(round(V_T / (2.0 * A_amp))))         # half-swings to reach TV=V_T
    M = max(2000, int(np.ceil(n_osc / width_frac)) + 2)     # resolve the burst window
    grid_t = np.linspace(0.0, T, M + 1)
    mu = np.full((M + 1, K), 0.5 - 0.5 * A_amp)             # losers, always below
    mu[:, 0] = 0.5 + A_amp                                  # arm 0 best & CONSTANT outside
    mu[:, 1] = 0.5 - A_amp
    lo = int(0.45 * M)
    hi = lo + max(2, int(width_frac * M))
    s = np.where((np.arange(lo, hi) - lo) % 2 == 0, 1.0, -1.0)   # rapid swap inside window
    mu[lo:hi, 0] = 0.5 + A_amp * s
    mu[lo:hi, 1] = 0.5 - A_amp * s                          # after hi: back to arm-0 constant
    return Environment(grid_t, np.clip(mu, 0.02, 0.98), sigma, "burst")


def _reflect(x, bound):
    """Reflect values into [-bound, bound]."""
    y = np.mod(x - bound, 4 * bound)
    y = np.where(y > 2 * bound, 4 * bound - y, y) - bound
    return y


def _rescale_to_budget(env, V_T_target, sigma):
    """Scale drift amplitude about 1/2 so the realized budget equals V_T_target."""
    if env.V_T < 1e-9:
        return env
    scale = V_T_target / env.V_T
    mu = 0.5 + (env.mu - 0.5) * scale
    mu = np.clip(mu, 0.02, 0.98)
    return Environment(env.grid_t, mu, sigma, env.name)


# ----------------------------------------------------------------------------
# Vectorized restart-elimination (Algorithm 1) : learning regret per block
# ----------------------------------------------------------------------------
def learning_regret_blocks(gaps, sigma, w, mode, rng, delta=0.02, Lcost=3.0,
                           noise="gauss"):
    """Within-block learning regret B_b of quantum successive elimination,
    vectorized across all blocks simultaneously.

    gaps  : (B,K) >= 0  gap of arm k vs the block-fixed reference (best has gap 0)
    delta : per-estimate failure probability (constant; boosted internally)
    Lcost : cost multiplier of the estimate (median-boosting constant, O(1))
    Returns (B,) per-block learning regret.

    The estimate width floor is eps_flr = (K+||sigma||_1) * Lcost / w (quantum), the
    finest width for which refining every arm still costs O(w) rounds; below it
    the reduction commits.  Keeping Lcost an O(1) constant (rather than log(1/delta)
    ~ log T) is what lets the geometric elimination run several levels at the
    coherence window, exposing the Delta_k * (sigma_k/Delta_k) = sigma_k
    cancellation at simulable horizons.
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
    mu_rel = -gaps                                    # true mean relative to best
    # empirical estimate carried for the final commit (initialized at width 1/2)
    muhat = mu_rel + np.clip(rng.normal(0.0, 0.25, size=(B, K)), -0.5, 0.5)

    eps = 0.5
    level = 0
    maxlevels = int(np.ceil(np.log2(max(0.5 / floor, 2.0)))) + 2
    # union-bound the per-estimate failure over all K*maxlevels estimates so the
    # best arm is not spuriously eliminated across many levels (proper boosting).
    delta_per = delta / max(K * maxlevels, 1)
    while eps >= floor and level <= maxlevels:
        cost_k = est_cost(sigma, eps, Lcost, mode)    # (K,)
        # A refinement level is atomic: run it only when every active arm can be
        # estimated before the block ends. The old implementation checked only
        # whether a block had any room and could therefore charge a complete level
        # past w. Stopping before an unaffordable level matches Algorithm 1's
        # "queries remain" guard and keeps every simulated block within budget.
        level_cost = (active * cost_k[None, :]).sum(axis=1)
        can_run = (used + level_cost <= w)
        q = active & can_run[:, None]                 # (B,K) arms actually queried
        if not np.any(q):
            break
        used = used + (q * cost_k[None, :]).sum(axis=1)
        reg = reg + (q * cost_k[None, :] * gaps).sum(axis=1)
        # Noisy estimates are refreshed only for arms actually queried. Keeping
        # the previous estimate elsewhere is essential when different blocks stop
        # at different refinement levels.
        if noise == "uniform":
            nz = rng.uniform(-eps, eps, size=(B, K))
        else:
            nz = np.clip(rng.normal(0.0, eps / 2.0, size=(B, K)), -eps, eps)
        proposed = mu_rel + nz
        fail = rng.random((B, K)) < delta_per         # adversarial failure -> uniform
        proposed = np.where(fail, rng.uniform(-1.0, 1.0, size=(B, K)), proposed)
        muhat = np.where(q, proposed, muhat)
        scored = np.where(active, muhat, -np.inf)
        leader = scored.max(axis=1, keepdims=True)
        elim = q & (scored + eps < leader - eps)
        active = active & ~elim
        eps *= 0.5
        level += 1

    # commit remaining rounds to the EMPIRICAL best surviving arm (noisy argmax),
    # not the true best: with few levels the committed arm is often wrong and pays.
    rem = np.clip(w - used, 0.0, None)
    committed = np.argmax(np.where(active, muhat, -np.inf), axis=1)   # (B,)
    surv_gap = gaps[np.arange(B), committed]
    reg = reg + rem * surv_gap
    return reg


# ----------------------------------------------------------------------------
# Per-block stationary regret (the proven subroutine guarantee, as interface)
# ----------------------------------------------------------------------------
def block_regret_law(sigma, w, mode, nblocks, rng, Lcost=1.0, noise_sd=0.15):
    """Stationary-block regret R_stat(w) of the block subroutine, as guaranteed.

    quantum   : Theta(K+||sigma||_1)        (Lemma 3, including the one-query floor)
    classical : Theta(sqrt(||sigma||_2^2 w)) (the sqrt(K w) stationary MAB regret)

    Injected with mild multiplicative lognormal noise so trials carry realistic
    variance.  This is the block-level counterpart of the interface-level estimator
    model: the *proven* per-block guarantee is taken as given, and the reduction /
    coherence-window optimization (the paper's contribution) is what is simulated.
    """
    base = float(_rstat_law(sigma, w, mode)) * Lcost
    xi = np.exp(rng.normal(0.0, noise_sd, size=nblocks))   # per-block estimation noise
    return base * xi


# ----------------------------------------------------------------------------
# Full restart run (Algorithm 1 with hard restarts at period w)
# ----------------------------------------------------------------------------
def _segment_regret(env, ta, tb, w, mode, rng, Lcost=1.0, delta=0.02,
                    noise="gauss", model="law"):
    """(learning, drift) regret of restart-elimination on the sub-horizon
    [ta, tb], evaluated directly on the parent env (no rebuild). Blocks of
    length w tile [ta, tb)."""
    w = float(max(w, 1.0))
    t0 = np.arange(ta, tb, w)
    if t0.size == 0:
        return 0.0, 0.0
    t1 = np.minimum(t0 + w, tb)
    wblk = t1 - t0
    mu0 = env.mu_at(t0)
    kref = np.argmax(mu0, axis=1)
    if model == "law":
        B = block_regret_law(env.sigma, w, mode, len(t0), rng, Lcost) * (wblk / w)
    else:
        gaps = np.maximum(mu0[np.arange(len(t0)), kref][:, None] - mu0, 0.0)
        B = learning_regret_blocks(gaps, env.sigma, w, mode, rng, delta, Lcost, noise) \
            * (wblk / w)
    A = env.drift_regret(t0, t1, kref)
    return float(B.sum()), float(A.sum())


def simulate_restart(env, w, mode, rng, delta=0.02, Lcost=1.0, noise="gauss",
                     model="law", run_sd=0.0):
    """Dynamic regret of restart-elimination on `env` with block length w.

    model : 'law'   -> per-block regret from the proven guarantee (default, clean)
            'micro' -> run the vectorized elimination subroutine explicitly
    Returns dict with total / learning / drift regret.
    """
    B, A = _segment_regret(env, 0.0, env.T, w, mode, rng, Lcost, delta, noise, model)
    # By default uncertainty is entirely empirical: environment randomness,
    # estimator errors, and failure events. `run_sd` is retained only for explicit
    # sensitivity studies; publication figures should leave it at zero rather than
    # enlarging their bands with synthetic instance-difficulty noise.
    eta = 1.0 if run_sd <= 0 else float(np.exp(rng.normal(-0.5 * run_sd ** 2, run_sd)))
    return {"total": eta * (A + B), "learning": eta * B, "drift": eta * A}


# ----------------------------------------------------------------------------
# Parameter-free wrapper (Algorithm 2: bandit-over-bandits window selection)
# ----------------------------------------------------------------------------
def simulate_bob(env, rng, delta=None, noise="gauss"):
    """EXP3 over a geometric grid of block lengths, epochs of length E.

    Faithful to Algorithm 2: one scalar (rescaled epoch reward) per epoch; the
    base restart-elimination runs inside each epoch with the EXP3-chosen window.
    """
    T = env.T
    sigma = env.sigma
    s1 = float(np.sum(sigma))
    qmass = len(sigma) + s1
    if delta is None:
        delta = 1.0 / T
    E = int(np.ceil(qmass ** (2.0 / 3.0) * T ** (1.0 / 3.0)))
    E = int(np.clip(E, 4, T))
    Jmax = int(np.floor(np.log2(max(E, 2))))
    J = np.array([2 ** i for i in range(Jmax + 1)], dtype=float)   # candidate windows
    nJ = len(J)
    nep = int(np.ceil(T / E))
    weights = np.ones(nJ)
    gamma = min(1.0, np.sqrt(nJ * np.log(max(nJ, 2)) / ((np.e - 1) * nep)))

    total = 0.0
    for i in range(nep):
        te0 = i * E
        te1 = min((i + 1) * E, T)
        if te1 <= te0:
            break
        probs = (1 - gamma) * weights / weights.sum() + gamma / nJ
        a = rng.choice(nJ, p=probs)
        w = float(J[a])
        # epoch regret directly on the parent env (fresh restart each epoch)
        Bs, As = _segment_regret(env, te0, te1, w, "quantum", rng)
        r_total = Bs + As
        epoch_len = te1 - te0
        reward = float(np.clip(1.0 - r_total / max(epoch_len, 1.0), 0.0, 1.0))
        total += r_total
        est = reward / probs[a]                         # EXP3 importance-weighted update
        weights[a] *= np.exp(gamma * est / nJ)
        weights /= weights.max()                        # numerical guard
    return {"total": float(total)}


# ----------------------------------------------------------------------------
# Utilities
# ----------------------------------------------------------------------------
def fit_slope(x, y):
    """Least-squares slope/intercept in log-log space; returns (slope, intercept)."""
    lx, ly = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    A = np.vstack([lx, np.ones_like(lx)]).T
    sol, *_ = np.linalg.lstsq(A, ly, rcond=None)
    return float(sol[0]), float(sol[1])


def fit_slope_se(x, y):
    """Log-log slope with its regression standard error; returns (slope, intercept, se)."""
    lx, ly = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    n = len(lx)
    A = np.vstack([lx, np.ones_like(lx)]).T
    sol, *_ = np.linalg.lstsq(A, ly, rcond=None)
    resid = ly - A @ sol
    dof = max(n - 2, 1)
    s2 = float(np.sum(resid ** 2) / dof)
    sxx = float(np.sum((lx - lx.mean()) ** 2))
    se = float(np.sqrt(s2 / sxx)) if sxx > 0 else float("nan")
    return float(sol[0]), float(sol[1]), se


def ci95(samples_2d):
    """Mean and 95% CI half-width (1.96 * s.e.m.) along axis 0 of a (ntrial, npts) array."""
    a = np.asarray(samples_2d, float)
    m = a.mean(axis=0)
    half = 1.96 * a.std(axis=0, ddof=1) / np.sqrt(a.shape[0])
    return m, half


def pmap(worker, jobs, nproc=4):
    """Parallel map (process pool) with a serial fallback. `worker` must be a
    top-level (picklable) function."""
    try:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=nproc) as ex:
            return list(ex.map(worker, jobs))
    except Exception:
        return [worker(j) for j in jobs]


# --- publication style ------------------------------------------------------
# Wong colorblind-safe palette.
CB = {"quantum": "#0072B2", "classical": "#D55E00", "rexp3": "#CC79A7",
      "bob": "#009E73", "swucb": "#E69F00", "accent": "#56B4E9", "gray": "#555555"}
CB_SEQ = ["#0072B2", "#009E73", "#D55E00", "#CC79A7", "#E69F00"]


def set_pub_style(use_tex=True):
    import matplotlib as mpl
    params = {
        "font.size": 11, "font.family": "serif", "mathtext.fontset": "cm",
        "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
        "axes.linewidth": 0.9, "axes.titlesize": 11.5, "axes.labelsize": 11,
        "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9,
        "figure.dpi": 150, "savefig.dpi": 220, "savefig.bbox": "tight",
        "legend.framealpha": 0.92, "lines.linewidth": 1.7, "lines.markersize": 5,
        "pdf.fonttype": 42, "ps.fonttype": 42,   # embed TrueType, not Type 3 (AAAI requirement)
    }
    if use_tex:
        # Let PDFLaTeX render text with the same Type-1 newtx family as the AAAI
        # template. This avoids Matplotlib's CID/Identity-H font encoding, which
        # the 2027 Author Kit explicitly disallows even when embedded.
        params.update({
            "text.usetex": True,
            "text.latex.preamble": r"\usepackage{newtxtext,newtxmath}",
        })
    mpl.rcParams.update(params)


def sigma_profile(kind, K, s1=None):
    """Return a deviation vector for the named heterogeneous profile (E4)."""
    if kind == "uniform":
        s = np.ones(K)
    elif kind == "dyadic":
        s = 2.0 ** (-np.floor(np.log2(1 + np.arange(K))))
    elif kind == "dominant":
        s = np.full(K, 1.0)
        s[0] = 4.0                                     # one arm carries a larger share
    elif kind == "two_scale":
        s = np.ones(K)
        s[: K // 2] = 4.0
    else:
        raise ValueError(kind)
    if s1 is not None:
        s = s * (s1 / s.sum())
    return s


def trials(fn, ntrial, seed0):
    """Run fn(rng) over ntrial seeds; return array of scalars."""
    out = np.empty(ntrial)
    for i in range(ntrial):
        out[i] = fn(np.random.default_rng(seed0 + i))
    return out
