"""Gate-level amplitude estimation with a time-indexed oracle (plan item X4).

One vote of canonical amplitude estimation, as in ``qae_drift`` (m phase
qubits, one reward qubit, 2M - 1 oracle calls, M = 2^m), compiled to the basis
{rz, sx, x, cx} using the gate decompositions in banditbench 2.1.0
(see tests/reference/generate.py).

    RY(a)        SX, RZ(a), SX, X               (chronological; exact in SU(2))
    CRY(a)       RY(a/2), CX, RY(-a/2), CX
    H            RZ(pi/2), SX, RZ(pi/2)         (up to a global phase)
    CZ(c, t)     H(t), CX(c, t), H(t)
    CP(a, c, t)  RZ(c, a/2), RZ(t, a/2), CX, RZ(t, -a/2), CX

Every oracle call is time-indexed: call n (n = 0 .. 2M - 2) applies
RY(2 theta_n), theta_n = arcsin sqrt(p_n), to the reward qubit, so a drifting
mean changes the angle from call to call.  The chronology is the backend's:
the preparation call, Hadamards on the phase qubits, then for phase bit
j = 0 .. m-1 the 2^j controlled Grover iterates CZ, CRY(-2 theta_t), CZ,
CRY(2 theta_{t+1}) (inverse call at round t, forward call at round t + 1),
then the swaps and the inverse QFT.  Without noise the output law equals
``qae_drift.vote_law(p, m, "ry")``; tests/test_circuit.py checks this, and
checks the gate list against the backend's own compiler.

The backend's level-1 folding is applied as gates are emitted (SX SX -> X,
X X -> I, RZ RZ -> RZ(sum) on the same wire, never across an oracle call); on
this circuit it changes nothing.

Noise, as in the backend's NOISE_PROTOCOL (illustrative channels, not a device
model):

* per-gate: after every compiled gate, local depolarization of its k qubits,
  D_p(rho) = (1 - p) rho + p I_S / 2^k (x) Tr_S rho, with p = p2 after CX and
  p1 = p2 / 10 after one-qubit gates;
* per-oracle: D_p on the reward qubit after every oracle call.

Measurement and reset are ideal.  Noiseless votes run on a state vector, noisy
ones on the density matrix (n = m + 1 qubits; m = 8 is a 512 x 512 matrix).
"""

from __future__ import annotations

import math

import numpy as np

RZ, SX, X, CX, CALL = 0, 1, 2, 3, 9
NAMES = {RZ: "rz", SX: "sx", X: "x", CX: "cx"}


# ----------------------------------------------------------------------------
# Circuit construction
# ----------------------------------------------------------------------------
class _Builder:
    def __init__(self):
        self.ops = []          # (code, q0, q1, angle)

    def one(self, code, q, a=0.0):
        ops = self.ops
        if ops:
            pc, pq0, pq1, pa = ops[-1]
            if pc == code and pq0 == q and pq1 == -1:
                if code == SX:
                    ops.pop()
                    if ops and ops[-1][0] == X and ops[-1][1] == q and ops[-1][2] == -1:
                        ops.pop()
                    else:
                        ops.append((X, q, -1, 0.0))
                    return
                if code == X:
                    ops.pop()
                    return
                if code == RZ:
                    ops.pop()
                    s = pa + a
                    if s != 0.0:
                        ops.append((RZ, q, -1, s))
                    return
        ops.append((code, q, -1, float(a)))

    def cx(self, c, t):
        self.ops.append((CX, c, t, 0.0))

    def call(self):
        self.ops.append((CALL, -1, -1, 0.0))

    # composite gates
    def ry(self, a, q):
        self.one(SX, q)
        self.one(RZ, q, a)
        self.one(SX, q)
        self.one(X, q)

    def cry(self, a, c, t):
        self.ry(a / 2.0, t)
        self.cx(c, t)
        self.ry(-a / 2.0, t)
        self.cx(c, t)

    def h(self, q):
        self.one(RZ, q, math.pi / 2)
        self.one(SX, q)
        self.one(RZ, q, math.pi / 2)

    def cz(self, c, t):
        self.h(t)
        self.cx(c, t)
        self.h(t)

    def cp(self, a, c, t):
        self.one(RZ, c, a / 2.0)
        self.one(RZ, t, a / 2.0)
        self.cx(c, t)
        self.one(RZ, t, -a / 2.0)
        self.cx(c, t)


def call_angles(ps):
    """RY angles 2 arcsin sqrt(p) of the oracle calls."""
    ps = np.clip(np.asarray(ps, float), 0.0, 1.0)
    return 2.0 * np.arcsin(np.sqrt(ps))


def build_vote(ps, m):
    """Compiled op list of one vote whose 2M - 1 calls prepare Pr[high] = ps[n]."""
    M = 1 << m
    ang = call_angles(ps)
    if len(ang) != 2 * M - 1:
        raise ValueError("a vote uses 2M - 1 oracle calls")
    r = m                       # reward qubit (most significant bit)
    b = _Builder()
    b.ry(ang[0], r)
    b.call()
    for q in range(m):
        b.h(q)
    t = 1
    for c in range(m):
        for _ in range(1 << c):
            b.cz(c, r)
            b.cry(-ang[t], c, r)
            b.call()
            b.cz(c, r)
            b.cry(ang[t + 1], c, r)
            b.call()
            t += 2
    for q in range(m // 2):
        s = m - 1 - q
        b.cx(q, s)
        b.cx(s, q)
        b.cx(q, s)
    for j in range(m):
        for k in range(j):
            b.cp(-math.pi / (1 << (j - k)), k, j)
        b.h(j)
    return b.ops


def resources(m):
    """Qubits, compiled gate counts, depth and noise locations of one vote."""
    ops = build_vote(np.full(2 * (1 << m) - 1, 0.3), m)
    n = m + 1
    counts = {name: 0 for name in NAMES.values()}
    clocks = [0] * n
    for code, q0, q1, _ in ops:
        if code == CALL:
            continue
        counts[NAMES[code]] += 1
        qs = (q0,) if q1 < 0 else (q0, q1)
        tick = max(clocks[q] for q in qs) + 1
        for q in qs:
            clocks[q] = tick
    one_q = counts["rz"] + counts["sx"] + counts["x"]
    return {"m": m, "M": 1 << m, "qubits": n, "oracle_calls": 2 * (1 << m) - 1,
            "rz": counts["rz"], "sx": counts["sx"], "x": counts["x"], "cx": counts["cx"],
            "one_qubit_gates": one_q, "gates": one_q + counts["cx"], "depth": max(clocks)}


# ----------------------------------------------------------------------------
# Simulation
# ----------------------------------------------------------------------------
_SXM = 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]])


class _Index:
    def __init__(self, n):
        self.n = n
        self.idx = np.arange(1 << n, dtype=np.int64)
        self._bit = {}
        self._perm = {}

    def bit(self, q):
        if q not in self._bit:
            self._bit[q] = ((self.idx >> q) & 1).astype(bool)
        return self._bit[q]

    def perm(self, c, t):
        key = (c, t)
        if key not in self._perm:
            if c < 0:
                self._perm[key] = self.idx ^ (1 << t)
            else:
                self._perm[key] = self.idx ^ (((self.idx >> c) & 1) << t)
        return self._perm[key]


def _phase(ix, q, a):
    return np.where(ix.bit(q), np.exp(0.5j * a), np.exp(-0.5j * a))


def _view(arr, shape):
    """A reshaped *view* (in-place updates must reach ``arr``)."""
    v = arr.reshape(shape)
    if not np.shares_memory(v, arr):
        raise RuntimeError("state array is not contiguous")
    return v


def _permute(rho, pm):
    """P rho P^T for a basis permutation, as a C-contiguous array."""
    return np.ascontiguousarray(rho[pm[:, None], pm[None, :]])


def _sx_rows(arr, q, n, U):
    """arr <- (U on qubit q) arr, acting on the first axis (length 2^n)."""
    v = _view(arr, (1 << (n - 1 - q), 2, -1))
    a0 = v[:, 0, :].copy()
    a1 = v[:, 1, :]
    v[:, 0, :] = U[0, 0] * a0 + U[0, 1] * a1
    v[:, 1, :] = U[1, 0] * a0 + U[1, 1] * a1


def _sx_cols(rho, q, n, U):
    """rho <- rho U^dagger on qubit q (second axis)."""
    D = 1 << n
    v = _view(rho, (D, 1 << (n - 1 - q), 2, 1 << q))
    a0 = v[:, :, 0, :].copy()
    a1 = v[:, :, 1, :]
    Uc = U.conj()
    v[:, :, 0, :] = a0 * Uc[0, 0] + a1 * Uc[0, 1]
    v[:, :, 1, :] = a0 * Uc[1, 0] + a1 * Uc[1, 1]


def _depolarize1(rho, q, n, p):
    if p <= 0.0:
        return
    hi, lo = 1 << (n - 1 - q), 1 << q
    v = _view(rho, (hi, 2, lo, hi, 2, lo))
    red = v[:, 0, :, :, 0, :] + v[:, 1, :, :, 1, :]
    v *= 1.0 - p
    red *= 0.5 * p
    v[:, 0, :, :, 0, :] += red
    v[:, 1, :, :, 1, :] += red


def _depolarize2(rho, qa, qb, n, p):
    if p <= 0.0:
        return
    h, lq = max(qa, qb), min(qa, qb)
    Dh, Dm, Dl = 1 << (n - 1 - h), 1 << (h - lq - 1), 1 << lq
    v = _view(rho, (Dh, 2, Dm, 2, Dl, Dh, 2, Dm, 2, Dl))
    red = (v[:, 0, :, 0, :, :, 0, :, 0, :] + v[:, 0, :, 1, :, :, 0, :, 1, :]
           + v[:, 1, :, 0, :, :, 1, :, 0, :] + v[:, 1, :, 1, :, :, 1, :, 1, :])
    v *= 1.0 - p
    red *= 0.25 * p
    for s in (0, 1):
        for u in (0, 1):
            v[:, s, :, u, :, :, s, :, u, :] += red


def vote_law_gates(ps, m, p2=0.0, p1=None, p_oracle=0.0, ops=None, density=False):
    """Output law over y in {0..M-1} of one vote, by gate-level simulation.

    ``p2``/``p1``: per-gate depolarizing rates after CX / one-qubit gates
    (p1 defaults to p2 / 10); ``p_oracle``: per-oracle rate on the reward
    qubit after every call.  The two noise groups are separate models.
    ``density``: use the density matrix even without noise (for tests).
    """
    p1 = p2 / 10.0 if p1 is None else p1
    if (p1 > 0 or p2 > 0) and p_oracle > 0:
        raise ValueError("per-gate and per-oracle noise are separate experiment groups")
    ops = build_vote(ps, m) if ops is None else ops
    n = m + 1
    D = 1 << n
    M = 1 << m
    ix = _Index(n)
    noisy = p1 > 0 or p2 > 0 or p_oracle > 0 or density
    if not noisy:
        psi = np.zeros(D, complex)
        psi[0] = 1.0
        for code, q0, q1, a in ops:
            if code == RZ:
                psi *= _phase(ix, q0, a)
            elif code == SX:
                _sx_rows(psi, q0, n, _SXM)
            elif code == X:
                psi = psi[ix.perm(-1, q0)]
            elif code == CX:
                psi = psi[ix.perm(q0, q1)]
        d = np.abs(psi) ** 2
    else:
        rho = np.zeros((D, D), complex)
        rho[0, 0] = 1.0
        for code, q0, q1, a in ops:
            if code == RZ:
                ph = _phase(ix, q0, a)
                rho *= ph[:, None]
                rho *= ph.conj()[None, :]
                _depolarize1(rho, q0, n, p1)
            elif code == SX:
                _sx_rows(rho, q0, n, _SXM)
                _sx_cols(rho, q0, n, _SXM)
                _depolarize1(rho, q0, n, p1)
            elif code == X:
                rho = _permute(rho, ix.perm(-1, q0))
                _depolarize1(rho, q0, n, p1)
            elif code == CX:
                rho = _permute(rho, ix.perm(q0, q1))
                _depolarize2(rho, q0, q1, n, p2)
            elif code == CALL:
                _depolarize1(rho, m, n, p_oracle)
        d = np.real(np.diag(rho))
    law = d[:M] + d[M:]
    law = np.clip(law, 0.0, None)
    return law / law.sum()
