"""Model-A simulator for the non-stationary (variation-budget) quantum MAB paper.

This is the non-stationary counterpart of the author's stationary Model-A
simulator (`qsb_sim.py`), and it reuses that setup verbatim wherever the two
settings agree:

  * cost model      -- `qme_cost` (the two-ledger convention, cost floor max(1,.),
                       C_qmc = 1, natural log), identical to qsb_sim.
  * emulated QME    -- error uniform in [-eps, eps]; with probability delta a wide
                       failure draw; identical to qsb_sim.
  * regret ledger   -- `Clock`, a sorted log-spaced horizon grid with linear
                       pro-rating inside a batch; identical to qsb_sim.
  * confidence      -- anytime schedule delta_m = delta/(2 m^2); identical to qsb_sim.

The ONE genuine change forced by non-stationarity: the arm means drift with the
round index t, so the oracle is time-varying.  A QME call issued at round t0 that
is charged n rounds plays its arm across the window [t0, t0+n); the reward means
move over that window, the regret it accrues is the exact moving-optimum integral
int_{t0}^{t0+n} (mu*(t) - mu_arm(t)) dt, and the returned estimate is within eps of
the DRIFT-AVERAGED mean of the arm over the window (Lemma 2), matching the paper's
Section 7 statement.

Because the drift is indexed by the round count, and the quantum and classical
ledgers advance at different rates (n_q vs n_c per estimate), the "one trajectory,
two ledgers" trick of the stationary code no longer applies: a quantum-priced run
and a classical-priced run see different within-block drift.  So each pricing is a
separate run on the SAME drifting environment, each carrying a single ledger.  The
quantum vs classical exponent separation then comes only from the estimator cost
(sigma/eps vs (sigma/eps)^2), exactly as in the theory.

Author: (anonymous for submission)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


# ============================================================================
# 1. Cost model and confidence schedule  (verbatim from qsb_sim.py)
# ============================================================================

def qme_cost(eps: float, delta: float, sigma: float) -> Tuple[int, int]:
    """Rounds charged by one QME call under the quantum and classical ledgers.

        quantum   : ceil( max(1, sigma/eps)     * ln(1/delta) )
        classical : ceil( max(1, (sigma/eps)^2) * ln(1/delta) )
    """
    log_term = math.log(1.0 / delta)
    nq = math.ceil(max(1.0, sigma / eps) * log_term)
    nc = math.ceil(max(1.0, (sigma / eps) ** 2) * log_term)
    return nq, nc


class ConfidenceSchedule:
    """Anytime schedule delta_m = delta / (2 m^2), one global operation counter."""

    def __init__(self, delta: float):
        self.delta = delta
        self.m = 0

    def next(self) -> float:
        self.m += 1
        return self.delta / (2.0 * self.m ** 2)


# ============================================================================
# 2. Regret ledger  (Clock, verbatim from qsb_sim.py)
# ============================================================================

@dataclass
class Clock:
    """One ledger: walks a sorted horizon grid, pro-rating regret inside a batch."""

    grid: np.ndarray
    curve: np.ndarray = field(init=False)
    rounds: float = 0.0
    regret: float = 0.0
    _ptr: int = 0

    def __post_init__(self):
        self.curve = np.full(len(self.grid), np.nan)

    def charge(self, n_rounds: float, per_round_regret: float) -> None:
        new_rounds = self.rounds + n_rounds
        while self._ptr < len(self.grid) and self.grid[self._ptr] <= new_rounds:
            t = self.grid[self._ptr]
            self.curve[self._ptr] = self.regret + per_round_regret * (t - self.rounds)
            self._ptr += 1
        self.rounds = new_rounds
        self.regret += per_round_regret * n_rounds

    @property
    def done(self) -> bool:
        return self._ptr >= len(self.grid)


# ============================================================================
# 3. Drifting environment (the non-stationary part)
# ============================================================================

@dataclass
class DriftEnv:
    """Time-varying arm means mu_k(t), t in [0, T], with total variation <= V_T.

    Stored piecewise-linearly on a fixed node grid (independent of any restart
    window), with cumulative integrals so that the moving-optimum regret of any
    round window [a, b) is exact and O(1) to evaluate at horizons up to 1e15.
    """

    node_t: np.ndarray                     # (M+1,)   node round-indices, 0..T
    mu: np.ndarray                         # (M+1, K) arm means at nodes
    sigma: float                           # bounded-variance parameter (cost model)

    def __post_init__(self):
        self.node_t = np.asarray(self.node_t, float)
        self.mu = np.asarray(self.mu, float)
        self.K = self.mu.shape[1]
        self.T = float(self.node_t[-1])
        self.V_T = float(np.sum(np.max(np.abs(np.diff(self.mu, axis=0)), axis=1)))
        dt = np.diff(self.node_t)
        if np.any(dt <= 0):
            raise ValueError("DriftEnv requires a strictly increasing node grid")
        segA = 0.5 * (self.mu[1:] + self.mu[:-1]) * dt[:, None]        # per-arm integral
        self.Cint = np.vstack([np.zeros((1, self.K)), np.cumsum(segA, 0)])   # (M+1,K)

        # Refine at all pairwise arm crossings. Between consecutive refined
        # knots the moving optimum is linear, so its integral is exact.
        knots = [self.node_t]
        for i in range(self.K):
            for j in range(i + 1, self.K):
                d0 = self.mu[:-1, i] - self.mu[:-1, j]
                d1 = self.mu[1:, i] - self.mu[1:, j]
                den = d1 - d0
                mask = np.abs(den) > 1e-15
                frac = np.zeros_like(den)
                frac[mask] = -d0[mask] / den[mask]
                inside = mask & (frac > 1e-12) & (frac < 1.0 - 1e-12)
                if np.any(inside):
                    knots.append(self.node_t[:-1][inside] + frac[inside] * dt[inside])
        self.opt_t = np.unique(np.concatenate(knots))
        opt_values = np.vstack(
            [np.interp(self.opt_t, self.node_t, self.mu[:, k]) for k in range(self.K)]
        )
        self.opt_mu = opt_values.max(axis=0)
        opt_dt = np.diff(self.opt_t)
        segM = 0.5 * (self.opt_mu[1:] + self.opt_mu[:-1]) * opt_dt
        self.Mint = np.concatenate([[0.0], np.cumsum(segM)])

    def means_at(self, t: float) -> np.ndarray:
        return np.array([np.interp(t, self.node_t, self.mu[:, k]) for k in range(self.K)])

    def _cint(self, k: int, t: float) -> float:
        tc = float(np.clip(t, self.node_t[0], self.node_t[-1]))
        ix = int(np.clip(np.searchsorted(self.node_t, tc, side="right") - 1,
                         0, len(self.node_t) - 2))
        h = tc - self.node_t[ix]
        seglen = self.node_t[ix + 1] - self.node_t[ix]
        slope = (self.mu[ix + 1, k] - self.mu[ix, k]) / seglen
        return float(self.Cint[ix, k] + self.mu[ix, k] * h + 0.5 * slope * h * h)

    def _mint(self, t: float) -> float:
        tc = float(np.clip(t, self.opt_t[0], self.opt_t[-1]))
        ix = int(np.clip(np.searchsorted(self.opt_t, tc, side="right") - 1,
                         0, len(self.opt_t) - 2))
        h = tc - self.opt_t[ix]
        seglen = self.opt_t[ix + 1] - self.opt_t[ix]
        slope = (self.opt_mu[ix + 1] - self.opt_mu[ix]) / seglen
        return float(self.Mint[ix] + self.opt_mu[ix] * h + 0.5 * slope * h * h)

    def mean_avg(self, k: int, a: float, b: float) -> float:
        """Drift-averaged mean of arm k over the round window [a, b)."""
        if b <= a:
            return float(np.interp(a, self.node_t, self.mu[:, k]))
        return (self._cint(k, b) - self._cint(k, a)) / (b - a)

    def regret_window(self, k: int, a: float, b: float) -> float:
        """Exact int_a^b (mu*(t) - mu_k(t)) dt for playing arm k over [a, b)."""
        if b <= a:
            return 0.0
        opt = self._mint(b) - self._mint(a)
        arm = self._cint(k, b) - self._cint(k, a)
        return max(opt - arm, 0.0)

    # --- vectorized helpers (for the fast across-blocks path) ---------------
    def means_at_many(self, ts: np.ndarray) -> np.ndarray:
        """Arm means at an array of round-indices ts. Returns (len(ts), K)."""
        ts = np.asarray(ts, float)
        out = np.empty((ts.shape[0], self.K))
        for k in range(self.K):
            out[:, k] = np.interp(ts, self.node_t, self.mu[:, k])
        return out

    def drift_regret_blocks(self, kref: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Vectorized int_a^b (mu*(t) - mu_{kref}(t)) dt over many blocks."""
        def cumulative(ts, grid, values, cumulative):
            tc = np.clip(np.asarray(ts, float), grid[0], grid[-1])
            ix = np.searchsorted(grid, tc, side="right") - 1
            ix = np.clip(ix, 0, len(grid) - 2)
            h = tc - grid[ix]
            seglen = grid[ix + 1] - grid[ix]
            slope = (values[ix + 1] - values[ix]) / seglen
            return cumulative[ix] + values[ix] * h + 0.5 * slope * h ** 2

        opt = (
            cumulative(b, self.opt_t, self.opt_mu, self.Mint)
            - cumulative(a, self.opt_t, self.opt_mu, self.Mint)
        )
        ca = np.empty((a.shape[0], self.K))
        cb = np.empty((a.shape[0], self.K))
        for k in range(self.K):
            ca[:, k] = cumulative(a, self.node_t, self.mu[:, k], self.Cint[:, k])
            cb[:, k] = cumulative(b, self.node_t, self.mu[:, k], self.Cint[:, k])
        arm = np.take_along_axis(cb - ca, kref[:, None], axis=1)[:, 0]
        return np.maximum(opt - arm, 0.0)


# ============================================================================
# 4. Time-varying Model-A oracle (single ledger / single pricing)
# ============================================================================

@dataclass
class NSOracle:
    """Non-stationary Model-A oracle.  One pricing mode ('quantum'|'classical'),
    one regret ledger; the arm played by a QME call drifts across the window it
    is charged."""

    env: DriftEnv
    rng: np.random.Generator
    clock: Clock
    pricing: str                           # 'quantum' or 'classical'
    n_calls: int = 0
    n_failures: int = 0

    def qme(self, arm: int, eps: float, delta: float) -> float:
        """One QME call on arm `arm` to accuracy eps, confidence delta.  Charges
        the exact moving-optimum regret over the window it occupies; returns the
        drift-averaged mean plus an eps-error (Lemma 2)."""
        nq, nc = qme_cost(eps, delta, self.env.sigma)
        n = nq if self.pricing == "quantum" else nc
        t0 = self.clock.rounds
        t1 = t0 + n
        mbar = self.env.mean_avg(arm, t0, t1)
        if self.rng.random() < delta:                        # estimator failure
            err = float(self.rng.normal(0.0, 10.0 * self.env.sigma))
            self.n_failures += 1
        else:
            err = float(self.rng.uniform(-eps, eps))
        reg = self.env.regret_window(arm, t0, t1)
        self.clock.charge(n, reg / n if n > 0 else 0.0)
        self.n_calls += 1
        return mbar + err

    def play(self, arm: int, n_rounds: float) -> None:
        """Commit / tail: play a fixed arm for n_rounds (moving-optimum regret)."""
        if n_rounds <= 0:
            return
        t0 = self.clock.rounds
        reg = self.env.regret_window(arm, t0, t0 + n_rounds)
        self.clock.charge(n_rounds, reg / n_rounds)

    @property
    def rounds(self) -> float:
        return self.clock.rounds

    @property
    def done(self) -> bool:
        return self.clock.done


# ============================================================================
# 5. Exploratory stationary-block surrogate: radius-halving UCB
# ============================================================================

INITIAL_RADIUS_FACTOR = 2.0
RADIUS_SHRINK = 0.5


def run_block(oracle: NSOracle, delta_est: float, w: float,
              block_start: float, eps_floor: float) -> None:
    """One hard-restart block of length ~w rounds: fresh state, radius-halving
    UCB over the K arms, then commit the block tail to the empirically best arm.
    This is an exploratory surrogate, not Algorithm 1's complete-active-set
    successive-elimination update. All estimation is drift-averaged by the oracle.

    Each estimate uses a constant confidence delta_est (the stationary MAB code's
    convention, delta = 0.01), not the anytime delta_m schedule: with a restart
    every w rounds there are Theta(T/w) blocks and millions of operations, so an
    m-growing schedule would drive delta to zero and inflate every later cost."""
    K = oracle.env.K
    sigma = oracle.env.sigma
    r = [INITIAL_RADIUS_FACTOR * sigma] * K
    mu_hat = [0.0] * K

    def block_room() -> bool:
        return (oracle.rounds - block_start) < w and not oracle.done

    # init: one estimate per arm at the coarse radius
    for k in range(K):
        init_eps = min(r[k], 0.5)
        nq, nc = qme_cost(init_eps, delta_est, sigma)
        cost = nq if oracle.pricing == "quantum" else nc
        if not block_room() or oracle.rounds - block_start + cost > w:
            remaining = max(w - (oracle.rounds - block_start), 0.0)
            oracle.play(0, remaining)
            return
        mu_hat[k] = oracle.qme(k, init_eps, delta_est)

    # main: repeatedly refine the optimistic arm by halving its radius
    while block_room():
        ucb = [mu_hat[k] + r[k] for k in range(K)]
        chosen = int(np.argmax(ucb))
        next_radius = max(r[chosen] * RADIUS_SHRINK, eps_floor)
        nq, nc = qme_cost(next_radius, delta_est, sigma)
        cost = nq if oracle.pricing == "quantum" else nc
        if oracle.rounds - block_start + cost > w:
            break
        r[chosen] = next_radius
        mu_hat[chosen] = oracle.qme(chosen, r[chosen], delta_est)
        if r[chosen] <= eps_floor:
            break

    # commit the remainder of the block to the current empirical best
    if block_room():
        best = int(np.argmax(mu_hat))
        remaining = w - (oracle.rounds - block_start)
        oracle.play(best, remaining)


# ============================================================================
# 6. Hard restarts at a fixed window w
# ============================================================================

def coherence_window(complexity: float, T: float, V_T: float, pricing: str) -> float:
    """Theory-optimal restart period.

    `complexity` is Q_sigma=K+||sigma||_1 for quantum pricing and
    ||sigma||_2 for classical pricing. The classical expression follows by
    balancing T||sigma||_2/sqrt(w) against V_T w.
    """
    V_T = max(V_T, 1e-12)
    if pricing == "quantum":
        return float(np.clip(math.sqrt(complexity * T / V_T), 2.0, T))
    return float(np.clip((complexity * T / V_T) ** (2.0 / 3.0), 2.0, T))


def run_restart(env: DriftEnv, T: float, w: float, pricing: str,
                grid: np.ndarray, rng: np.random.Generator,
                delta: float = 0.01) -> dict:
    """The exploratory UCB surrogate with hard restarts every ~w rounds.
    `delta` is the constant per-estimate confidence (stationary MAB convention).
    Returns the regret curve on `grid`."""
    if pricing == "quantum":
        eps_floor = (env.K + env.sigma * env.K) / w
    else:
        eps_floor = math.sqrt(env.K * env.sigma * env.sigma / w)
    oracle = NSOracle(env, rng, Clock(np.asarray(grid, float)), pricing)
    while not oracle.done and oracle.rounds < T:
        block_start = oracle.rounds
        run_block(oracle, delta, w, block_start, eps_floor)
        if oracle.rounds <= block_start:            # safety: no progress
            oracle.play(0, w)
    # fill any horizons beyond what was reached with the final regret
    curve = oracle.clock.curve.copy()
    curve[np.isnan(curve)] = oracle.clock.regret
    return {"curve": curve, "V_T": env.V_T, "w": w,
            "n_calls": oracle.n_calls, "n_failures": oracle.n_failures}


# ============================================================================
# 6b. Fast path: total regret, vectorized across restart blocks
# ============================================================================

def restart_regret(env: DriftEnv, T: float, w: float, pricing: str,
                   rng: np.random.Generator, delta: float = 0.01) -> dict:
    """Total dynamic regret of the radius-halving UCB surrogate under one pricing,
    evaluated on all T/w independent hard-restart blocks at once. It uses the
    same per-estimate cost and atomic budget checks as `run_restart`, while
    vectorization scales to millions of blocks.

    Returns learning + drift regret via the Proposition-1 decomposition:
      learning: within-block elimination regret vs the block-start-best arm;
      drift:    exact moving-optimum integral of that reference over the block.
    """
    K, sigma = env.K, env.sigma
    w = float(max(w, 2.0))
    starts_all = np.arange(0.0, T, w)
    Btot = len(starts_all)
    p = 1 if pricing == "quantum" else 2
    log_term = math.log(1.0 / delta)
    init_eps = min(INITIAL_RADIUS_FACTOR * sigma, 0.5)
    c0 = math.ceil(max(1.0, (sigma / init_eps) ** p) * log_term)
    if pricing == "quantum":
        floor = max((K + K * sigma) / w, 1e-6)
    else:
        floor = max(math.sqrt(K * sigma * sigma / w), 1e-6)
    chunk = 2_000_000                                    # bound peak memory at ~10^9 blocks

    learn = 0.0
    drift = 0.0
    for lo in range(0, Btot, chunk):
        starts = starts_all[lo:lo + chunk]
        B = len(starts)
        ends = np.minimum(starts + w, T)
        wblk = ends - starts
        ix = np.arange(B)
        mu0 = env.means_at_many(starts)
        kref = np.argmax(mu0, axis=1)
        gaps = np.maximum(mu0[ix, kref][:, None] - mu0, 0.0)

        r = np.full((B, K), init_eps)
        init_cost = float(K * c0)
        initialized = init_cost <= w
        used = np.full(B, init_cost if initialized else 0.0)
        reg = c0 * gaps.sum(axis=1) if initialized else np.zeros(B)
        if initialized:
            muhat = -gaps + rng.uniform(-init_eps, init_eps, size=(B, K))
        else:
            muhat = np.zeros((B, K))
        # radius-halving UCB: re-estimate only the optimistic arm, halving toward the gap
        for _ in range(60):
            chosen = np.argmax(muhat + r, axis=1)
            rc = np.maximum(r[ix, chosen] * RADIUS_SHRINK, floor)
            cost = np.ceil(np.maximum(1.0, (sigma / rc) ** p) * log_term)
            can_run = initialized & (used + cost <= w) & (r[ix, chosen] > floor)
            if not can_run.any():
                break
            used = used + can_run * cost
            reg = reg + can_run * cost * gaps[ix, chosen]
            r[ix, chosen] = np.where(can_run, rc, r[ix, chosen])
            est = np.where(rng.random(B) < delta, rng.uniform(-1.0, 1.0, size=B),
                           -gaps[ix, chosen] + rng.uniform(-rc, rc))
            muhat[ix, chosen] = np.where(can_run, est, muhat[ix, chosen])

        rem = np.clip(w - used, 0.0, None)
        committed = np.argmax(muhat, axis=1)
        reg = (reg + rem * gaps[ix, committed]) * (wblk / w)
        learn += float(reg.sum())
        drift += float(env.drift_regret_blocks(kref, starts, ends).sum())

    return {"total": learn + drift, "learning": learn, "drift": drift,
            "V_T": env.V_T, "w": w, "nblocks": Btot}


# ============================================================================
# 7. Algorithm 2: bandit-over-bandits window selection (parameter-free)
# ============================================================================

def run_bob(env: DriftEnv, T: float, pricing: str, grid: np.ndarray,
            rng: np.random.Generator, delta: float = 0.01) -> dict:
    """EXP3 over a geometric grid of restart windows, epochs of length E; the base
    the UCB surrogate runs inside each epoch with the EXP3-chosen window (no knowledge
    of V_T).  Regret is read on the parent ledger's horizon grid."""
    sigma1 = env.sigma * env.K
    E = float(np.clip(sigma1 ** (2.0 / 3.0) * T ** (1.0 / 3.0), 4.0, T))
    J = np.array([2.0 ** i for i in range(int(math.floor(math.log2(max(E, 2)))) + 1)])
    nJ = len(J)
    nep = int(math.ceil(T / E))
    weights = np.ones(nJ)
    gamma = min(1.0, math.sqrt(nJ * math.log(max(nJ, 2)) / ((math.e - 1) * max(nep, 1))))

    oracle = NSOracle(env, rng, Clock(np.asarray(grid, float)), pricing)
    for i in range(nep):
        if oracle.done or oracle.rounds >= T:
            break
        probs = (1 - gamma) * weights / weights.sum() + gamma / nJ
        a = int(rng.choice(nJ, p=probs))
        w = float(J[a])
        epoch_end = min((i + 1) * E, T)
        reg_before = oracle.clock.regret
        # run Alg 1 restarts inside this epoch
        while not oracle.done and oracle.rounds < epoch_end:
            bs = oracle.rounds
            run_block(oracle, delta, min(w, epoch_end - bs), bs, max(sigma1 / w, 1e-9))
            if oracle.rounds <= bs:
                oracle.play(0, min(w, epoch_end - bs))
        reg_epoch = oracle.clock.regret - reg_before
        reward = float(np.clip(1.0 - reg_epoch / max(epoch_end - i * E, 1.0), 0.0, 1.0))
        weights[a] *= math.exp(gamma * (reward / probs[a]) / nJ)
        weights /= weights.max()
    curve = oracle.clock.curve.copy()
    curve[np.isnan(curve)] = oracle.clock.regret
    return {"curve": curve, "V_T": env.V_T}


# ============================================================================
# 8. Drift environments, calibrated to a target budget V_T
# ============================================================================

def _grid_nodes(V_T: float, cap: int = 200_000) -> int:
    return int(min(cap, max(2000, 4 * int(V_T) + 1)))


def env_random_walk(T: float, K: int, sigma: float, V_T: float,
                    rng: np.random.Generator) -> DriftEnv:
    """Independent reflected random walks (BGZ worst-case flavor); budget calibrated
    to V_T."""
    M = _grid_nodes(V_T)
    node_t = np.linspace(0.0, T, M + 1)
    steps = rng.choice([-1.0, 1.0], size=(M, K))
    walk = np.vstack([np.zeros((1, K)), np.cumsum(steps, 0)])
    walk = _reflect(walk, 1.0)
    mu = 0.5 + 0.25 * walk
    env = DriftEnv(node_t, np.clip(mu, 0.02, 0.98), sigma)
    return _rescale(env, V_T)


def env_sinusoid(T: float, K: int, sigma: float, V_T: float,
                 rng: np.random.Generator) -> DriftEnv:
    M = _grid_nodes(V_T)
    node_t = np.linspace(0.0, T, M + 1)
    n_osc = max(1.0, V_T / 2.0)
    freqs = n_osc * (0.6 + 0.8 * rng.random(K)) / T
    phases = 2 * np.pi * rng.random(K)
    mu = 0.5 + 0.25 * np.sin(2 * np.pi * freqs[None, :] * node_t[:, None] + phases[None, :])
    env = DriftEnv(node_t, np.clip(mu, 0.02, 0.98), sigma)
    return _rescale(env, V_T)


def env_needle(T: float, K: int, sigma: float, V_T: float,
               rng: np.random.Generator, H: Optional[float] = None,
               eps: Optional[float] = None) -> DriftEnv:
    """Two-value location-needle instance (the lower-bound construction): one arm
    raised by eps per batch of length H, redrawn i.i.d. at boundaries."""
    s1 = sigma * K
    if H is None:
        H = max(2.0, math.sqrt(s1 * T / max(V_T, 1e-12)))
    if eps is None:
        eps = float(np.clip(0.5 * V_T * H / T, 1e-4, 0.25))
    nb = max(1, int(round(T / H)))
    bnd = np.linspace(0.0, T, nb + 1)
    node_t = np.repeat(bnd, 2)[1:-1]
    needles = rng.integers(0, K, size=nb)
    mu_b = np.full((nb, K), 0.5)
    mu_b[np.arange(nb), needles] = 0.5 + eps
    mu = np.repeat(mu_b, 2, axis=0)
    return DriftEnv(node_t, mu, sigma)


def _reflect(x, b):
    y = np.mod(x - b, 4 * b)
    return np.where(y > 2 * b, 4 * b - y, y) - b


def _rescale(env: DriftEnv, V_T_target: float) -> DriftEnv:
    if env.V_T < 1e-9:
        return env
    mu = 0.5 + (env.mu - 0.5) * (V_T_target / env.V_T)
    return DriftEnv(env.node_t, np.clip(mu, 0.02, 0.98), env.sigma)


# ============================================================================
# 9. Horizon grid + slope fit
# ============================================================================

def horizon_grid(T_max: float, n: int = 40, t_min: float = 1e3) -> np.ndarray:
    return np.unique(np.round(np.logspace(math.log10(t_min), math.log10(T_max), n)))


def fit_slope(x, y):
    lx, ly = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    A = np.vstack([lx, np.ones_like(lx)]).T
    sol, *_ = np.linalg.lstsq(A, ly, rcond=None)
    return float(sol[0]), float(sol[1])
