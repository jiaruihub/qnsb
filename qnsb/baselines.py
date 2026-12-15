"""Classical non-stationary baselines on actual reward samples (plan item X2).

Every method plays one arm per round on the same environment, sees the same
reward draws and is charged the exact per-round dynamic regret
mu*_t - mu_{a_t, t}, with means evaluated at the round midpoint t + 1/2.

Rewards.  Y_{k,t} = mu_{k,t} + sigma_k * s_{k,t}, where s_{k,t} = +-1 is a fixed
hash of (reward seed, k, t).  Each reward therefore has mean mu_{k,t} and
standard deviation sigma_k, as in the surrogate's estimator ledgers, and every
method sees the same draw if it pulls arm k at round t (common random numbers,
so method comparisons are paired).  Rexp3 needs rewards in [0, 1] and receives
(Y - lo) / span with lo = -max sigma and span = 1 + 2 max sigma.

Methods (one tuned parameter each, a window or its equivalent):

* ``se_restart``  successive elimination with sample means, restarted every w
                  rounds; level r samples every active arm up to
                  ceil(Lcl * max{1, (sigma_k/eps_r)^2}) samples, eps_r = 2^-r,
                  then eliminates arms with mean + eps_r < best - eps_r; a level
                  that does not fit in the block is not started, and the block
                  commits to the empirical best survivor.
* ``sw_ucb``      sliding-window UCB (Garivier and Moulines 2011), window tau,
                  padding B sqrt(xi log min(t, tau) / N).
* ``d_ucb``       discounted UCB (Garivier and Moulines 2011), discount
                  gamma = 1 - 1/tau, padding 2B sqrt(xi log n_t / N).
* ``rexp3``       Rexp3 (Besbes, Gur and Zeevi 2014): EXP3 restarted every
                  Delta rounds with gamma = min{1, sqrt(K log K / ((e-1) Delta))}.

All loops are compiled with numba.  Policy randomness (Rexp3's draws, the arm a
block with no samples commits to) comes from a separate hash stream.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

_GOLD = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_KA = np.uint64(0xD1B54A32D192ED03)
_KB = np.uint64(0x8CB92BA72F3D8DD7)
_S30 = np.uint64(30)
_S27 = np.uint64(27)
_S31 = np.uint64(31)
_S11 = np.uint64(11)
_S63 = np.uint64(63)
_ONE = np.uint64(1)


@njit(inline="always")
def _mix(z):
    z = z + _GOLD
    z = (z ^ (z >> _S30)) * _M1
    z = (z ^ (z >> _S27)) * _M2
    return z ^ (z >> _S31)


@njit(inline="always")
def _hash3(seed, a, b):
    z = _mix(seed ^ (np.uint64(a) * _KA))
    return _mix(z ^ (np.uint64(b) * _KB))


@njit(inline="always")
def _sign(seed, k, t):
    return 1.0 if (_hash3(seed, k, t) >> _S63) & _ONE else -1.0


@njit(inline="always")
def _u01(seed, k, t):
    return float(_hash3(seed, k, t) >> _S11) * (1.0 / 9007199254740992.0)


@njit(inline="always")
def _advance(grid, j, x):
    n = grid.shape[0]
    while j < n - 2 and grid[j + 1] <= x:
        j += 1
    return j


@njit(inline="always")
def _arm_mean(grid, mu, j, x, k):
    h = (x - grid[j]) / (grid[j + 1] - grid[j])
    return mu[j, k] + (mu[j + 1, k] - mu[j, k]) * h


@njit(inline="always")
def _opt_mean(opt_t, opt_mu, jo, x):
    h = (x - opt_t[jo]) / (opt_t[jo + 1] - opt_t[jo])
    return opt_mu[jo] + (opt_mu[jo + 1] - opt_mu[jo]) * h


# ----------------------------------------------------------------------------
# Fixed-arm check (used by the tests): regret of always playing arm k
# ----------------------------------------------------------------------------
@njit(cache=True)
def fixed_arm(grid, mu, opt_t, opt_mu, T, k):
    j = 0
    jo = 0
    reg = 0.0
    for t in range(T):
        x = t + 0.5
        j = _advance(grid, j, x)
        jo = _advance(opt_t, jo, x)
        reg += _opt_mean(opt_t, opt_mu, jo, x) - _arm_mean(grid, mu, j, x, k)
    return reg


@njit(cache=True)
def reward_signs(seed, K, T):
    """The +-1 reward signs s_{k,t} (tests only)."""
    out = np.empty((K, T))
    for k in range(K):
        for t in range(T):
            out[k, t] = _sign(seed, k, t)
    return out


# ----------------------------------------------------------------------------
# Restarted successive elimination with sample means
# ----------------------------------------------------------------------------
@njit(cache=True)
def se_restart(grid, mu, opt_t, opt_mu, T, sigma, w, Lcl, rseed, pseed):
    K = mu.shape[1]
    w = max(1, w)
    n = np.zeros(K, np.int64)
    S = np.zeros(K)
    target = np.zeros(K, np.int64)
    active = np.ones(K, np.bool_)
    j = 0
    jo = 0
    reg = 0.0
    t = 0
    blk = 0
    while t < T:
        tb = min(t + w, T)
        for k in range(K):
            n[k] = 0
            S[k] = 0.0
            active[k] = True
        nact = K
        r = 1
        while nact > 1 and r <= 60:
            eps = 0.5 ** r
            need = 0
            for k in range(K):
                if active[k]:
                    ratio = sigma[k] / eps
                    target[k] = int(math.ceil(Lcl * max(1.0, ratio * ratio)))
                    if target[k] > n[k]:
                        need += target[k] - n[k]
            if need > tb - t:
                break
            for k in range(K):
                if active[k]:
                    while n[k] < target[k]:
                        x = t + 0.5
                        j = _advance(grid, j, x)
                        jo = _advance(opt_t, jo, x)
                        m = _arm_mean(grid, mu, j, x, k)
                        S[k] += m + sigma[k] * _sign(rseed, k, t)
                        n[k] += 1
                        reg += _opt_mean(opt_t, opt_mu, jo, x) - m
                        t += 1
            best = -1e300
            for k in range(K):
                if active[k] and S[k] / n[k] > best:
                    best = S[k] / n[k]
            for k in range(K):
                if active[k] and S[k] / n[k] + eps < best - eps:
                    active[k] = False
                    nact -= 1
            r += 1
        # commit to the empirical best survivor (lowest index on ties)
        c = -1
        best = -1e300
        for k in range(K):
            if active[k] and n[k] > 0 and S[k] / n[k] > best:
                best = S[k] / n[k]
                c = k
        if c < 0:
            c = int(_u01(pseed, 1, blk) * K) % K
        while t < tb:
            x = t + 0.5
            j = _advance(grid, j, x)
            jo = _advance(opt_t, jo, x)
            reg += _opt_mean(opt_t, opt_mu, jo, x) - _arm_mean(grid, mu, j, x, c)
            t += 1
        blk += 1
    return reg


# ----------------------------------------------------------------------------
# Sliding-window UCB
# ----------------------------------------------------------------------------
@njit(cache=True)
def sw_ucb(grid, mu, opt_t, opt_mu, T, sigma, tau, xi, B, rseed, buf_a):
    """``buf_a`` holds the last ``tau`` actions (any unsigned integer dtype wide
    enough for K; length >= tau when tau < T).  The reward that leaves the
    window is recomputed from its round and arm, which gives exactly the value
    added tau rounds earlier, so only the actions are stored (one or two bytes
    per round instead of sixteen: the horizon sweep runs windows up to 3e8)."""
    K = mu.shape[1]
    tau = max(1, min(tau, T))
    evict = tau < T
    N = np.zeros(K, np.int64)
    S = np.zeros(K)
    j = 0
    jo = 0
    jold = 0
    reg = 0.0
    for t in range(T):
        x = t + 0.5
        j = _advance(grid, j, x)
        jo = _advance(opt_t, jo, x)
        a = -1
        lg = math.log(max(min(t, tau), 1))
        best = -1e300
        for k in range(K):
            if N[k] == 0:
                a = k
                break
            v = S[k] / N[k] + B * math.sqrt(xi * lg / N[k])
            if v > best:
                best = v
                a = k
        m = _arm_mean(grid, mu, j, x, a)
        y = m + sigma[a] * _sign(rseed, a, t)
        reg += _opt_mean(opt_t, opt_mu, jo, x) - m
        if evict:
            pos = t % tau
            if t >= tau:
                ao = np.int64(buf_a[pos])
                told = t - tau
                xold = told + 0.5
                jold = _advance(grid, jold, xold)
                yold = _arm_mean(grid, mu, jold, xold, ao) + sigma[ao] * _sign(rseed, ao, told)
                N[ao] -= 1
                S[ao] -= yold
                if N[ao] == 0:
                    S[ao] = 0.0
            buf_a[pos] = a
        N[a] += 1
        S[a] += y
    return reg


# ----------------------------------------------------------------------------
# Discounted UCB
# ----------------------------------------------------------------------------
@njit(cache=True)
def d_ucb(grid, mu, opt_t, opt_mu, T, sigma, gamma, xi, B, rseed):
    K = mu.shape[1]
    N = np.zeros(K)
    S = np.zeros(K)
    played = np.zeros(K, np.bool_)
    ntot = 0.0
    j = 0
    jo = 0
    reg = 0.0
    for t in range(T):
        x = t + 0.5
        j = _advance(grid, j, x)
        jo = _advance(opt_t, jo, x)
        a = -1
        lg = math.log(max(ntot, 1.0))
        best = -1e300
        for k in range(K):
            if not played[k] or N[k] <= 1e-300:
                a = k
                break
            v = S[k] / N[k] + 2.0 * B * math.sqrt(xi * lg / N[k])
            if v > best:
                best = v
                a = k
        m = _arm_mean(grid, mu, j, x, a)
        y = m + sigma[a] * _sign(rseed, a, t)
        reg += _opt_mean(opt_t, opt_mu, jo, x) - m
        for k in range(K):
            N[k] *= gamma
            S[k] *= gamma
        N[a] += 1.0
        S[a] += y
        played[a] = True
        ntot = ntot * gamma + 1.0
    return reg


# ----------------------------------------------------------------------------
# Rexp3
# ----------------------------------------------------------------------------
@njit(cache=True)
def rexp3(grid, mu, opt_t, opt_mu, T, sigma, batch, lo, span, rseed, pseed):
    K = mu.shape[1]
    batch = max(1, min(batch, T))
    gam = min(1.0, math.sqrt(K * math.log(K) / ((math.e - 1.0) * batch)))
    W = np.ones(K)
    Wsum = float(K)
    j = 0
    jo = 0
    reg = 0.0
    for t in range(T):
        if t % batch == 0:
            for k in range(K):
                W[k] = 1.0
            Wsum = float(K)
        elif t % 1024 == 0:
            Wsum = 0.0
            for k in range(K):
                Wsum += W[k]
        x = t + 0.5
        j = _advance(grid, j, x)
        jo = _advance(opt_t, jo, x)
        u = _u01(pseed, 0, t)
        acc = 0.0
        a = K - 1
        for k in range(K):
            acc += (1.0 - gam) * W[k] / Wsum + gam / K
            if u < acc:
                a = k
                break
        pa = (1.0 - gam) * W[a] / Wsum + gam / K
        m = _arm_mean(grid, mu, j, x, a)
        y = m + sigma[a] * _sign(rseed, a, t)
        reg += _opt_mean(opt_t, opt_mu, jo, x) - m
        xs = min(max((y - lo) / span, 0.0), 1.0)
        neww = W[a] * math.exp(gam * xs / (pa * K))
        Wsum += neww - W[a]
        W[a] = neww
        if neww > 1e200:
            Wsum = 0.0
            for k in range(K):
                W[k] = W[k] / neww
                Wsum += W[k]
    return reg


# ----------------------------------------------------------------------------
# Python-facing wrappers
# ----------------------------------------------------------------------------
METHODS = ("se_restart", "sw_ucb", "d_ucb", "rexp3")
UCB_XI = 0.6


def env_arrays(env):
    return (np.ascontiguousarray(env.grid_t, dtype=np.float64),
            np.ascontiguousarray(env.mu, dtype=np.float64),
            np.ascontiguousarray(env.opt_t, dtype=np.float64),
            np.ascontiguousarray(env.opt_mu, dtype=np.float64))


def nominal_scale(method, K, sigma, T, V):
    """The theory-tuned window (or batch, or effective memory) of each method."""
    V = max(float(V), 1e-12)
    if method == "se_restart":
        s2 = float(np.sqrt(np.sum(np.asarray(sigma) ** 2)))
        return (s2 * T / (2.0 * V)) ** (2.0 / 3.0)
    # Rexp3's batch, also used as the window of SW-UCB and the memory of D-UCB
    return (K * np.log(max(K, 2))) ** (1.0 / 3.0) * (T / V) ** (2.0 / 3.0)


def run_method(method, env, window, rseed, pseed, Lcl=None, xi=UCB_XI, B=None):
    """Total dynamic regret of one classical method on ``env``.

    ``window`` is the restart period (se_restart), sliding window (sw_ucb),
    effective memory 1/(1-gamma) (d_ucb) or batch length (rexp3), in rounds.
    """
    grid, mu, opt_t, opt_mu = env_arrays(env)
    T = int(round(env.T))
    sigma = np.ascontiguousarray(env.sigma, dtype=np.float64)
    smax = float(sigma.max())
    B = 2.0 * smax if B is None else B
    rseed = np.uint64(rseed)
    pseed = np.uint64(pseed)
    win = int(max(1, min(round(window), T)))
    if method == "se_restart":
        Lcl = 2.0 * np.log(2.0 / 0.05) if Lcl is None else Lcl
        return se_restart(grid, mu, opt_t, opt_mu, T, sigma, win, Lcl, rseed, pseed)
    if method == "sw_ucb":
        dtype = np.uint8 if sigma.shape[0] <= 256 else np.uint16
        buf_a = np.empty(win if win < T else 1, dtype)
        return sw_ucb(grid, mu, opt_t, opt_mu, T, sigma, win, xi, B, rseed, buf_a)
    if method == "d_ucb":
        gamma = 1.0 - 1.0 / max(window, 1.0)
        return d_ucb(grid, mu, opt_t, opt_mu, T, sigma, gamma, xi, B, rseed)
    if method == "rexp3":
        return rexp3(grid, mu, opt_t, opt_mu, T, sigma, win, -smax, 1.0 + 2.0 * smax,
                     rseed, pseed)
    raise ValueError(method)
