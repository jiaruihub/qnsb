"""Exact amplitude estimation under a drifting oracle (plan item X3, Lemma 2).

Canonical amplitude estimation (phase estimation on the Grover iterate, m
phase bits, M = 2^m) on a two-point reward oracle whose mean drifts during the
request.  The joint state of the phase register and the reward register (an
M x d complex array) is propagated exactly, and every oracle call is
time-indexed: the n-th call of a request happens at round n and uses that
round's oracle.

Reward register basis for the canonical completion: 0 = initial state,
1 = low reward 1/2 - sigma, 2 = high reward 1/2 + sigma.  At round t the oracle
prepares Pr[high] = p_t = 1/2 + (mu_t - 1/2) / (2 sigma).

* ``givens``: Proposition 1's canonical completion, |init> -> |phi_t>,
  |phi_t> -> -|init>, identity on the rest (d = 3), as in the paper's check
  ``legacy/qae_alternating_completion.py``.
* ``ry``: the qubit completion |low> -> cos th_t |low> + sin th_t |high>
  (d = 2, the initial state is |low>); all its Grover iterates commute, which
  gives the closed form ``ry_vote_law_closed``.

One vote: a preparation call, then controlled Q^(2^j) on phase bit j for
j = 0..m-1, with Q_t = -(O_{t+1} S_0 O_t^dagger) S_x (inverse call at round t,
forward call at round t+1), then the inverse QFT: 2M - 1 calls.  Output y
decodes to mu_hat = 1/2 - sigma + 2 sigma sin^2(pi y / M).  A request is the
median of R votes on consecutive rounds (y folded to min(y, M - y), on which
the decoding is monotone); its exact law follows from a Poisson-binomial
recursion over the votes.
"""

from __future__ import annotations

import numpy as np

# ----------------------------------------------------------------------------
# Oracles
# ----------------------------------------------------------------------------


def oracle_givens(p):
    phi = np.array([0.0, np.sqrt(1.0 - p), np.sqrt(p)])
    e0 = np.array([1.0, 0.0, 0.0])
    return (np.eye(3) - np.outer(e0, e0) - np.outer(phi, phi)
            + np.outer(phi, e0) - np.outer(e0, phi))


def oracle_ry(p):
    th = np.arcsin(np.sqrt(p))
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s], [s, c]])


COMPLETIONS = {
    # name: (oracle(p), dimension, initial index, marked index)
    "givens": (oracle_givens, 3, 0, 2),
    "ry": (oracle_ry, 2, 0, 1),
}


def p_of_mu(mu, sigma):
    return 0.5 + (np.asarray(mu, float) - 0.5) / (2.0 * sigma)


def decode(y, M, sigma):
    return 0.5 - sigma + 2.0 * sigma * np.sin(np.pi * np.asarray(y) / M) ** 2


# ----------------------------------------------------------------------------
# One vote
# ----------------------------------------------------------------------------


def vote_law_oracles(oracles, m, init=0, mark=None):
    """Output law over y in {0..M-1} of one vote with time-indexed oracles.

    ``oracles``: sequence of 2M - 1 real or complex d x d unitaries, one per
    round (index 0 is the preparation call).
    """
    M = 2 ** m
    d = oracles[0].shape[0]
    mark = d - 1 if mark is None else mark
    if len(oracles) != 2 * M - 1:
        raise ValueError("a vote uses 2M - 1 oracle calls")
    S0 = np.eye(d)
    S0[init, init] = -1.0
    Sx = np.eye(d)
    Sx[mark, mark] = -1.0
    e0 = np.zeros(d)
    e0[init] = 1.0
    st = np.empty((M, d), dtype=complex)
    st[:] = (oracles[0] @ e0)[None, :] / np.sqrt(M)
    xs = np.arange(M)
    t = 1
    for j in range(m):
        ctrl = ((xs >> j) & 1).astype(bool)
        sub = st[ctrl]
        for _ in range(2 ** j):
            Q = -(oracles[t + 1] @ S0 @ oracles[t].conj().T) @ Sx
            sub = sub @ Q.T
            t += 2
        st[ctrl] = sub
    amp = np.fft.fft(st, axis=0) / np.sqrt(M)
    prob = (np.abs(amp) ** 2).sum(axis=1)
    return prob / prob.sum()


def vote_law(ps, m, completion="givens"):
    """Output law of one vote whose rounds have high-reward probabilities ``ps``."""
    oracle, _, init, mark = COMPLETIONS[completion]
    return vote_law_oracles([oracle(p) for p in ps], m, init, mark)


def textbook_law(p, m):
    """Stationary law: equal mixture of Fejer kernels at +-M theta / pi."""
    M = 2 ** m
    theta = np.arcsin(np.sqrt(p))
    y = np.arange(M)

    def fejer(x):
        x = np.asarray(x, float)
        num = np.sin(np.pi * x) ** 2
        den = (M * np.sin(np.pi * x / M)) ** 2
        out = np.ones_like(x)
        nz = np.abs(den) > 1e-300
        out[nz] = num[nz] / den[nz]
        return out

    f = M * theta / np.pi
    return 0.5 * fejer(f - y) + 0.5 * fejer(-f - y)


def ry_vote_law_closed(ps, m):
    """Closed form for the qubit completion: Q_t rotates by th_t + th_{t+1}.

    Bit j's controlled power rotates by A_j, the sum over its iterates, so
    P(y) = (1/2) sum_s (1/M^2) prod_j |1 + exp(i (s A_j - 2 pi 2^j y / M))|^2.
    """
    M = 2 ** m
    th = np.arcsin(np.sqrt(np.asarray(ps, float)))
    A = []
    t = 1
    for j in range(m):
        a = 0.0
        for _ in range(2 ** j):
            a += th[t] + th[t + 1]
            t += 2
        A.append(a)
    y = np.arange(M)
    out = np.zeros(M)
    for s in (1.0, -1.0):
        prod = np.ones(M)
        for j in range(m):
            prod *= np.abs(1.0 + np.exp(1j * (s * A[j] - 2.0 * np.pi * (2 ** j) * y / M))) ** 2
        out += 0.5 * prod / M ** 2
    return out


# ----------------------------------------------------------------------------
# Median of R votes
# ----------------------------------------------------------------------------


def fold(prob):
    """Law over f = min(y, M - y) in {0..M/2}."""
    M = len(prob)
    out = np.zeros(M // 2 + 1)
    for y, pr in enumerate(prob):
        out[min(y, M - y)] += pr
    return out


def median_law(folded_laws):
    """Exact law of the median of independent votes (odd count) over f."""
    R = len(folded_laws)
    if R % 2 == 0:
        raise ValueError("median of an odd number of votes")
    need = R // 2 + 1
    cdfs = np.cumsum(np.asarray(folded_laws), axis=1)       # (R, F)
    F = cdfs.shape[1]
    p_med_le = np.empty(F)
    for f in range(F):
        dist = np.zeros(R + 1)
        dist[0] = 1.0
        for r in range(R):
            q = cdfs[r, f]
            dist[1:] = dist[1:] * (1.0 - q) + dist[:-1] * q
            dist[0] *= 1.0 - q
        p_med_le[f] = dist[need:].sum()
    law = np.diff(np.concatenate([[0.0], p_med_le]))
    return np.clip(law, 0.0, None)


def request_law(mu_rounds, sigma, m, R, completion="givens"):
    """Laws of a median-of-R request whose rounds have means ``mu_rounds``.

    Returns (folded values f, median law over f, list of per-vote folded laws).
    """
    M = 2 ** m
    n = 2 * M - 1
    mu_rounds = np.asarray(mu_rounds, float)
    if len(mu_rounds) != R * n:
        raise ValueError("a request uses R (2M - 1) rounds")
    ps = p_of_mu(mu_rounds, sigma)
    if np.any(ps < -1e-12) or np.any(ps > 1 + 1e-12):
        raise ValueError("mean outside the two-point support")
    ps = np.clip(ps, 0.0, 1.0)
    votes = [fold(vote_law(ps[r * n:(r + 1) * n], m, completion)) for r in range(R)]
    return np.arange(M // 2 + 1), median_law(votes), votes


# ----------------------------------------------------------------------------
# Drift paths over a request of N rounds (total variation D)
# ----------------------------------------------------------------------------


def ramp_path(N, center, D):
    return center - D / 2.0 + D * np.arange(N) / max(N - 1, 1)


def staircase_path(N, center, D, steps=16):
    k = np.minimum((np.arange(N) * steps) // N, steps - 1)
    return center - D / 2.0 + D * k / (steps - 1)


def jump_path(N, center, D, frac):
    return np.where(np.arange(N) < int(round(frac * N)), center - D / 2.0, center + D / 2.0)
