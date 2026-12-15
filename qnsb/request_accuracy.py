"""Accuracy of one estimation request under drift (experiment X6).

The mean of a two-point reward oracle drifts at a constant rate ``v`` per
oracle call, mu_t = mu_0 + v t, and every call of a request happens at its own
round.  A request that occupies L rounds therefore sees a drift D = v (L - 1).
Its error is the quantity Lemma 2 controls,

    max_t |mu_hat - mu_t|   over the request's rounds t,

and the reported number is the (1 - alpha)-quantile of that error.  No
estimator can do better than D / 2 on this metric, so a long request loses
accuracy to drift whatever it does with its samples, and a short one loses it
to statistics.  The best request length balances the two.

* Quantum: canonical amplitude estimation (phase estimation on the Grover
  iterate, M = 2^m grid points, 2M - 1 calls per vote) with the qubit (Ry)
  completion, and the median of R votes on consecutive rounds.  Its output
  law under any drift is exact: the Grover iterates of the qubit completion
  commute, so a vote's law has a closed form in the angle sums of its calls
  (``qnsb.qae_drift.ry_vote_law_closed``; checked there against the full
  state-vector simulation).  This module evaluates that closed form in
  vectorised form, which makes grids up to M = 2^18 cheap.
* Classical: the sample mean of L Bernoulli-type draws, one per round.  Its
  law (Poisson-binomial) is computed exactly for L <= ``N_EXACT`` and from an
  Edgeworth expansion with the exact cumulants of the ramp beyond that.

Both sides are tuned: the quantum request over (m, R), the classical one over
its length, each at every drift rate.  Balancing statistics against drift
predicts a best error of order (sigma v)^(1/2) at a length of order (sigma / v)^(1/2) for the
quantum request, and sigma^(2/3) v^(1/3) at a length of order (sigma / v)^(2/3)
for the classical one; with v = V_T / T these are the per-round versions of
the sqrt(V_T T) and V_T^(1/3) T^(2/3) regret rates.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import ndtr

from .qae_drift import decode, p_of_mu

N_EXACT = 4096          # classical laws are exact up to this length


# ----------------------------------------------------------------------------
# Quantum: one vote and the median of R votes
# ----------------------------------------------------------------------------


def vote_angle_sums(ps, m):
    """Angle sums A_0..A_{m-1} of one vote whose 2M - 1 calls have probabilities ``ps``.

    Bit j's controlled power Q^(2^j) uses calls 2^(j+1) - 1 .. 2^(j+2) - 2 (the
    call at index 0 is the preparation, whose angle does not enter the law).
    """
    ps = np.asarray(ps, float)
    M = 2 ** m
    if len(ps) != 2 * M - 1:
        raise ValueError("a vote uses 2M - 1 oracle calls")
    th = np.arcsin(np.sqrt(np.clip(ps, 0.0, 1.0)))
    starts = (1 << np.arange(1, m + 1)) - 1
    return np.add.reduceat(th, starts)


def folded_vote_law(ps, m):
    """Law of one vote over the folded output f = min(y, M - y), f = 0..M/2.

    Same law as ``fold(ry_vote_law_closed(ps, m))``.  The vote law is symmetric,
    P(y) = P(M - y), so only y <= M/2 is evaluated:
    2 P(y) = prod_j cos^2(A_j/2 - phi_j(y)) + prod_j cos^2(A_j/2 + phi_j(y)),
    phi_j(y) = pi ((2^j y) mod M) / M.
    """
    M = 2 ** m
    half = np.mod(vote_angle_sums(ps, m) / 2.0, np.pi)
    y = np.arange(M // 2 + 1, dtype=np.int64)
    minus = np.ones(M // 2 + 1)
    plus = np.ones(M // 2 + 1)
    for j in range(m):
        phi = (np.pi / M) * ((y << j) & (M - 1))
        minus *= np.cos(half[j] - phi) ** 2
        plus *= np.cos(half[j] + phi) ** 2
    law = minus + plus
    law[0] *= 0.5
    law[-1] *= 0.5
    return law


def median_law(folded_laws):
    """Exact law of the median of independent votes (odd count) over f."""
    folded_laws = np.asarray(folded_laws, float)
    R = folded_laws.shape[0]
    if R % 2 == 0:
        raise ValueError("median of an odd number of votes")
    cdfs = np.cumsum(folded_laws, axis=1)
    dist = np.zeros((R + 1, cdfs.shape[1]))
    dist[0] = 1.0
    for r in range(R):
        q = cdfs[r]
        dist[1:] = dist[1:] * (1.0 - q) + dist[:-1] * q
        dist[0] *= 1.0 - q
    le = dist[R // 2 + 1:].sum(axis=0)          # P(median <= f)
    return np.clip(np.diff(np.concatenate([[0.0], le])), 0.0, None)


# ----------------------------------------------------------------------------
# The error quantile
# ----------------------------------------------------------------------------


def quantile_error(values, probs, lo, hi, alpha):
    """(1 - alpha)-quantile of max(value - lo, hi - value) under ``probs``.

    For a mean that rises from ``lo`` to ``hi`` during the request this is the
    quantile of max_t |mu_hat - mu_t|.
    """
    err = np.maximum(np.asarray(values, float) - lo, hi - np.asarray(values, float))
    order = np.argsort(err, kind="stable")
    cum = np.cumsum(np.asarray(probs, float)[order])
    i = int(np.searchsorted(cum, (1.0 - alpha) * cum[-1]))
    return float(err[order][min(i, len(err) - 1)])


# ----------------------------------------------------------------------------
# Quantum requests on a ramp
# ----------------------------------------------------------------------------


def quantum_length(m, R):
    return R * (2 * 2 ** m - 1)


def quantum_errors(v, mu0, m, Rs, sigma=0.5, alpha=0.01):
    """Error quantile of median-of-R requests at grid size 2^m, for each R in ``Rs``.

    The request starts at round 0 with mean ``mu0``; vote r occupies rounds
    r (2M - 1) .. (r + 1)(2M - 1) - 1.
    """
    M = 2 ** m
    n = 2 * M - 1
    Rs = sorted(Rs)
    if any(R % 2 == 0 for R in Rs):
        raise ValueError("vote counts must be odd")
    values = decode(np.arange(M // 2 + 1), M, sigma)
    laws = []
    out = {}
    for R in Rs:
        while len(laws) < R:
            r = len(laws)
            mus = mu0 + v * (r * n + np.arange(n))
            ps = p_of_mu(mus, sigma)
            if ps.min() < -1e-12 or ps.max() > 1 + 1e-12:
                raise ValueError("mean outside the two-point support")
            laws.append(folded_vote_law(ps, m))
        law = median_law(laws[:R])
        out[R] = quantile_error(values, law, mu0, mu0 + v * (R * n - 1), alpha)
    return out


# ----------------------------------------------------------------------------
# Classical requests on a ramp
# ----------------------------------------------------------------------------


def poisson_binomial(ps):
    """Exact law of the number of successes among independent Bernoulli(ps)."""
    ps = np.asarray(ps, float)
    dist = np.zeros(len(ps) + 1)
    dist[0] = 1.0
    for k, p in enumerate(ps):
        dist[1:k + 2] = dist[1:k + 2] * (1.0 - p) + dist[:k + 1] * p
        dist[0] *= 1.0 - p
    return dist


def ramp_cumulants(p0, h, n):
    """First four cumulants of a Poisson-binomial sum with p_t = p0 + h t, t < n.

    Each cumulant is a sum of a polynomial g(p_t) of degree <= 4; expanding g
    around the centre c of the ramp leaves only the even power sums of the
    centred index, which are exact and positive (no cancellation).
    """
    c = p0 + h * (n - 1) / 2.0
    s2 = n * (n * n - 1.0) / 12.0                              # sum t'^2
    s4 = n * (n * n - 1.0) * (3.0 * n * n - 7.0) / 240.0       # sum t'^4
    a2 = h * h * s2 / 2.0                                       # times g''(c)
    a4 = h ** 4 * s4 / 24.0                                     # times g''''(c)
    k1 = n * c
    k2 = n * c * (1 - c) + a2 * (-2.0)
    k3 = n * (c - 3 * c * c + 2 * c ** 3) + a2 * (-6.0 + 12.0 * c)
    k4 = (n * (c - 7 * c * c + 12 * c ** 3 - 6 * c ** 4)
          + a2 * (-14.0 + 72.0 * c - 72.0 * c * c) + a4 * (-144.0))
    return k1, k2, k3, k4


def edgeworth_law(p0, h, n, width=12.0):
    """Approximate law of the ramp's success count on a window of +-``width`` sd.

    Edgeworth expansion to order n^(-1) (skewness, kurtosis and squared
    skewness terms) with a continuity correction.  Returns (counts, probs).
    """
    k1, k2, k3, k4 = ramp_cumulants(p0, h, n)
    sd = math.sqrt(k2)
    g1, g2 = k3 / k2 ** 1.5, k4 / k2 ** 2
    lo = max(0, int(math.floor(k1 - width * sd)) - 1)
    hi = min(n, int(math.ceil(k1 + width * sd)) + 1)
    s = np.arange(lo - 1, hi + 1, dtype=float)
    z = (s + 0.5 - k1) / sd
    pdf = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    corr = (g1 / 6.0 * (z ** 2 - 1) + g2 / 24.0 * (z ** 3 - 3 * z)
            + g1 * g1 / 72.0 * (z ** 5 - 10 * z ** 3 + 15 * z))
    cdf = ndtr(z) - pdf * corr
    if lo == 0:
        cdf[0] = 0.0
    if hi == n:
        cdf[-1] = 1.0
    probs = np.clip(np.diff(cdf), 0.0, None)
    return np.arange(lo, hi + 1), probs


def classical_law(mu0, v, n, sigma=0.5):
    """Law of the sample mean of n draws on the ramp: (values of mu_hat, probs)."""
    p0 = float(p_of_mu(mu0, sigma))
    h = v / (2.0 * sigma)
    if p0 < -1e-12 or p0 + h * (n - 1) > 1 + 1e-12:
        raise ValueError("mean outside the two-point support")
    if n <= N_EXACT:
        counts = np.arange(n + 1)
        probs = poisson_binomial(np.clip(p0 + h * np.arange(n), 0.0, 1.0))
    else:
        counts, probs = edgeworth_law(p0, h, n)
    values = 0.5 - sigma + 2.0 * sigma * counts / n
    return values, probs


def classical_error(v, mu0, n, sigma=0.5, alpha=0.01):
    values, probs = classical_law(mu0, v, n, sigma)
    return quantile_error(values, probs, mu0, mu0 + v * (n - 1), alpha)
