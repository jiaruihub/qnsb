"""Checks of the exact drifting-oracle amplitude estimation (X3)."""

import numpy as np
import pytest

from qnsb import qae_drift as Q


@pytest.mark.parametrize("completion", ["givens", "ry"])
@pytest.mark.parametrize("p,m", [(0.2, 5), (0.37, 6), (0.5, 4), (0.71, 7)])
def test_stationary_matches_textbook(completion, p, m):
    law = Q.vote_law(np.full(2 * 2 ** m - 1, p), m, completion)
    assert np.max(np.abs(law - Q.textbook_law(p, m))) < 1e-12


def test_ry_drift_matches_closed_form():
    m = 6
    rng = np.random.default_rng(0)
    ps = np.clip(0.4 + np.cumsum(rng.normal(0, 0.01, 2 * 2 ** m - 1)), 0.05, 0.95)
    sim = Q.vote_law(ps, m, "ry")
    assert np.max(np.abs(sim - Q.ry_vote_law_closed(ps, m))) < 1e-12


def test_legacy_alternating_completion_check():
    """Reproduces legacy/qae_alternating_completion.py (m = 6)."""
    m, M = 6, 64
    R = 2 * np.outer(np.eye(3)[0], np.eye(3)[0]) - np.eye(3)
    est = np.sin(np.pi * np.arange(M) / M) ** 2
    for p, err_fixed in ((0.2, 0.04), (0.37, 0.04)):
        O = Q.oracle_givens(p)
        fixed = Q.vote_law_oracles([O] * (2 * M - 1), m)
        alt = Q.vote_law_oracles([O @ np.linalg.matrix_power(R, t % 2)
                                  for t in range(2 * M - 1)], m)
        assert abs((fixed * np.abs(est - p)).sum() - err_fixed) < 0.01
        support = est[alt > 1e-9]
        assert np.all(np.isclose(support, 0.0) | np.isclose(support, 1.0))
        assert abs(alt[np.isclose(est, 1.0)].sum() - p) < 1e-9


def test_median_law_matches_monte_carlo():
    rng = np.random.default_rng(1)
    laws = [rng.dirichlet(np.ones(9)) for _ in range(5)]
    exact = Q.median_law(laws)
    draws = np.array([[rng.choice(9, p=l) for l in laws] for _ in range(40000)])
    emp = np.bincount(np.median(draws, axis=1).astype(int), minlength=9) / len(draws)
    assert np.max(np.abs(emp - exact)) < 0.01
    assert abs(exact.sum() - 1.0) < 1e-12


def test_stationary_matches_reference_sampler(banditbench):
    """Compare our exact law with 6,000 seeded draws from the certified sampler."""
    from scipy.stats import chisquare

    ref = banditbench["sampler"]
    assert ref["M"] == 64
    exact = Q.fold(Q.textbook_law(banditbench["p"], m=6))
    obs = np.asarray(ref["folded_counts"])
    n = 6000
    assert obs.shape == exact.shape and obs.sum() == n
    keep = exact * n >= 5
    o = np.append(obs[keep], obs[~keep].sum())
    e = np.append(exact[keep], exact[~keep].sum()) * n
    assert chisquare(o, e * o.sum() / e.sum()).pvalue > 1e-3
