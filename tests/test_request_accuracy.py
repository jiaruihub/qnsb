"""Exactness of the request-accuracy laws behind X6 (qnsb.request_accuracy)."""

import itertools
import math

import numpy as np
import pytest

from qnsb import qae_drift as Q
from qnsb import request_accuracy as A


def _drifting_ps(m, seed):
    rng = np.random.default_rng(seed)
    n = 2 * 2 ** m - 1
    return np.clip(np.linspace(0.15, 0.85, n) + rng.normal(0.0, 0.03, n), 0.0, 1.0)


@pytest.mark.parametrize("m", [2, 3, 4, 5, 6, 7, 8])
def test_vote_law_matches_the_closed_form(m):
    ps = _drifting_ps(m, m)
    ref = Q.fold(Q.ry_vote_law_closed(ps, m))
    assert np.max(np.abs(A.folded_vote_law(ps, m) - ref)) < 1e-12


@pytest.mark.parametrize("m", [3, 4, 5])
def test_vote_law_matches_the_state_vector(m):
    ps = _drifting_ps(m, 10 + m)
    ref = Q.fold(Q.vote_law(ps, m, completion="ry"))
    assert np.max(np.abs(A.folded_vote_law(ps, m) - ref)) < 1e-10


@pytest.mark.parametrize("R", [1, 3, 5, 7])
def test_median_law_matches_the_reference(R):
    rng = np.random.default_rng(R)
    laws = rng.dirichlet(np.ones(17), size=R)
    assert np.max(np.abs(A.median_law(laws) - Q.median_law(list(laws)))) < 1e-13


def test_poisson_binomial_by_enumeration():
    ps = np.array([0.1, 0.35, 0.5, 0.62, 0.9, 0.27])
    ref = np.zeros(len(ps) + 1)
    for bits in itertools.product((0, 1), repeat=len(ps)):
        ref[sum(bits)] += np.prod([p if b else 1 - p for p, b in zip(ps, bits)])
    assert np.max(np.abs(A.poisson_binomial(ps) - ref)) < 1e-15


@pytest.mark.parametrize("p0,h,n", [(0.3, 1e-4, 1000), (0.45, 2e-6, 5000), (0.2, 0.0, 77)])
def test_ramp_cumulants_match_direct_sums(p0, h, n):
    p = p0 + h * np.arange(n)
    ref = (p.sum(), (p * (1 - p)).sum(), (p * (1 - p) * (1 - 2 * p)).sum(),
           (p * (1 - p) * (1 - 6 * p * (1 - p))).sum())
    for got, want in zip(A.ramp_cumulants(p0, h, n), ref):
        assert got == pytest.approx(want, rel=1e-10, abs=1e-9)


@pytest.mark.parametrize("mu0,v", [(0.30, 0.0), (0.45, 1e-5), (0.37, 5e-5)])
def test_edgeworth_quantile_matches_the_exact_law(mu0, v):
    n = A.N_EXACT
    p0, h = A.p_of_mu(mu0, 0.5), v
    exact = A.poisson_binomial(p0 + h * np.arange(n))
    counts, approx = A.edgeworth_law(p0, h, n)
    hi = mu0 + v * (n - 1)
    e_exact = A.quantile_error(np.arange(n + 1) / n, exact, mu0, hi, 0.01)
    e_approx = A.quantile_error(counts / n, approx, mu0, hi, 0.01)
    assert abs(e_exact - e_approx) <= 1.0 / n + 1e-12


def test_classical_error_without_drift_is_the_normal_quantile():
    n, mu = 40_000, 0.4
    want = 2.5758 * math.sqrt(mu * (1 - mu) / n)
    assert A.classical_error(0.0, mu, n) == pytest.approx(want, rel=0.01)


@pytest.mark.parametrize("v", [1e-6, 1e-4])
def test_no_request_beats_half_the_drift(v):
    for m, errs in ((6, A.quantum_errors(v, 0.33, 6, [1, 5])),
                    (9, A.quantum_errors(v, 0.33, 9, [3]))):
        for R, e in errs.items():
            assert e >= v * (A.quantum_length(m, R) - 1) / 2 - 1e-15
    for n in (100, 5000):
        assert A.classical_error(v, 0.33, n) >= v * (n - 1) / 2 - 1e-15


def test_quantum_error_without_drift_falls_like_one_over_m():
    e = [max(A.quantum_errors(0.0, mu0, m, [9])[9] for mu0 in np.linspace(0.3, 0.45, 8))
         for m in (8, 10, 12)]
    assert 3.0 < e[0] / e[1] < 5.5 and 3.0 < e[1] / e[2] < 5.5
