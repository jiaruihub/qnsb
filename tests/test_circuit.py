"""Checks of the gate-level amplitude-estimation circuit (X4)."""

import numpy as np
import pytest

from qnsb import circuit as C
from qnsb import qae_drift as Q


def _drift(m, seed, lo=0.05, hi=0.95):
    rng = np.random.default_rng(seed)
    n = 2 * 2 ** m - 1
    return np.clip(0.35 + np.cumsum(rng.normal(0.0, 0.02, n)), lo, hi)


def _flip(law):
    """y -> (M - y) mod M."""
    return np.roll(law[::-1], 1)


@pytest.mark.parametrize("m", [2, 3, 4, 5, 6])
def test_noiseless_gates_match_exact_drifting_law(m):
    ps = _drift(m, m)
    gate = C.vote_law_gates(ps, m)
    exact = Q.vote_law(ps, m, "ry")
    err = min(np.max(np.abs(gate - exact)), np.max(np.abs(_flip(gate) - exact)))
    assert err < 1e-11
    # the folded law, which the estimator uses, needs no convention
    assert np.max(np.abs(Q.fold(gate) - Q.fold(exact))) < 1e-11


@pytest.mark.parametrize("m", [3, 4])
def test_density_matches_statevector_without_noise(m):
    ps = _drift(m, 10 + m)
    a = C.vote_law_gates(ps, m)
    b = C.vote_law_gates(ps, m, density=True)
    assert np.max(np.abs(a - b)) < 1e-12


def _random_rho(n, seed):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(2 ** n, 2 ** n)) + 1j * rng.normal(size=(2 ** n, 2 ** n))
    rho = A @ A.conj().T
    return rho / np.trace(rho)


def _ptrace_keep(rho, n, keep):
    """Reduced state on the qubits in ``keep`` (sorted), little-endian."""
    t = rho.reshape([2] * (2 * n))
    axes = [n - 1 - q for q in range(n)]          # tensor axis of qubit q
    drop = [q for q in range(n) if q not in keep]
    for q in sorted(drop, key=lambda q: -axes[q]):
        a = axes[q]
        cur = t.ndim // 2
        t = np.trace(t, axis1=a, axis2=a + cur)
        axes = [x - 1 if x > a else x for x in axes]
    d = 2 ** len(keep)
    return t.reshape(d, d)


@pytest.mark.parametrize("q", [0, 2])
def test_one_qubit_depolarizing(q):
    n = 3
    rho = _random_rho(n, 1)
    out = rho.copy()
    C._depolarize1(out, q, n, 0.3)
    assert abs(np.trace(out) - 1) < 1e-12
    assert np.allclose(out, out.conj().T)
    assert np.min(np.linalg.eigvalsh(out)) > -1e-12
    full = rho.copy()
    C._depolarize1(full, q, n, 1.0)
    rest = [k for k in range(n) if k != q]
    assert np.allclose(_ptrace_keep(full, n, [q]), np.eye(2) / 2)
    assert np.allclose(_ptrace_keep(full, n, rest), _ptrace_keep(rho, n, rest))
    # full depolarization of q is I/2 (x) Tr_q rho
    ref = np.kron(np.eye(2) / 2, _ptrace_keep(rho, n, rest)) if q == n - 1 else None
    if ref is not None:
        assert np.allclose(full, ref)


@pytest.mark.parametrize("qa,qb", [(0, 2), (3, 1)])
def test_two_qubit_depolarizing(qa, qb):
    n = 4
    rho = _random_rho(n, 2)
    full = rho.copy()
    C._depolarize2(full, qa, qb, n, 1.0)
    pair = sorted((qa, qb))
    rest = [k for k in range(n) if k not in pair]
    assert abs(np.trace(full) - 1) < 1e-12
    assert np.allclose(_ptrace_keep(full, n, pair), np.eye(4) / 4)
    assert np.allclose(_ptrace_keep(full, n, rest), _ptrace_keep(rho, n, rest))


def test_resource_counts_scale_linearly():
    a, b = C.resources(5), C.resources(6)
    assert a["qubits"] == 6 and b["qubits"] == 7
    # 6 CX per Grover iterate dominate; doubling M about doubles the gates
    assert 1.9 < b["cx"] / a["cx"] < 2.1


@pytest.mark.parametrize("m", [3, 4])
def test_gate_list_matches_reference_compiler(m, banditbench):
    ref = banditbench["compiled"][str(m)]
    ps = np.full(2 * 2 ** m - 1, banditbench["p"])
    ours = [f"{C.NAMES[c]} {q0}" if q1 < 0 else f"{C.NAMES[c]} {q0} {q1}"
            for c, q0, q1, _ in C.build_vote(ps, m) if c != C.CALL]
    assert ours == ref["gates"]
    res = C.resources(m)
    assert res["depth"] == ref["depth"]
    assert res["cx"] == ref["cx"]


@pytest.mark.parametrize("mode,noise", [
    ("ideal", {}),
    ("per-gate", {"p2": 0.01, "p1": 0.001}),
    ("per-oracle", {"p_oracle": 0.05}),
])
def test_law_matches_reference_simulator(mode, noise, banditbench):
    m = 3
    ps = np.full(2 * 2 ** m - 1, banditbench["p"])
    ours = C.vote_law_gates(ps, m, **noise)
    ref = np.asarray(banditbench["laws"][mode])
    assert ours.shape == ref.shape
    assert np.max(np.abs(ours - ref)) < 1e-10
