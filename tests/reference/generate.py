"""Regenerate the test data from the independent banditbench release, without qnsb.

From the repository root, with a local copy of the original release archive:

    python tests/reference/generate.py /path/to/Experiments-2.1.0.zip

The checked-in data used Python 3.12.15, NumPy 2.5.5, mpmath 1.4.1 and
psutil 7.2.2. The archive and its dependencies are only needed to regenerate
the data. Last bits of simulated probabilities can vary across platforms.
"""

import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np


ARCHIVE_SHA256 = "e36ede7bb53ca743c7a075fdc9895f83f39a401d1c6b0acebda60007a33a586f"


def generate(archive):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise SystemExit("Expected the original Experiments-2.1.0.zip archive")
    sys.path.insert(0, str(archive.resolve() / "Experiments"))
    from banditbench import circuits, gate_simulator, qae

    p = 0.3
    compiled = {}
    for m in (3, 4):
        ir, meta = circuits.build_qae_circuit(p, m, None, True, {})
        # Keep the full ordered list of gates and operands, omitting barriers.
        gates = [" ".join([g["name"], *map(str, g["qubits"])])
                 for g in ir["gates"] if g["name"] != "barrier"]
        compiled[str(m)] = {"depth": meta["compiled_depth"],
                            "cx": meta["compiled_gate_counts"]["cx"], "gates": gates}

    laws = {}
    for noise in (None, {"mode": "per-gate", "p2": 0.01, "p1": 0.001},
                  {"mode": "per-oracle", "p_oracle": 0.05}):
        ir, meta = circuits.build_qae_circuit(p, 3, noise, True, {})
        law, _ = gate_simulator.simulate_circuit(ir, noise=meta["noise"], resources={})
        laws[noise["mode"] if noise else "ideal"] = np.asarray(law, float).tolist()

    # Compare one vote with the textbook distribution before taking a median.
    plan = qae.plan_qae("1/8", math.log(0.01), "1/2", "1/2")
    M = plan["M"]
    one_vote = dict(plan, R=1)
    rng = np.random.default_rng(7)
    counts = [0] * (M // 2 + 1)
    for _ in range(6000):
        state = {}
        qae.sample_qae(one_vote, p, rng, state=state)
        y = state["votes"][0]
        counts[min(y, M - y)] += 1
    return {"p": p, "compiled": compiled, "laws": laws,
            "sampler": {"M": M, "folded_counts": counts}}


if __name__ == "__main__":
    data = generate(Path(sys.argv[1]))
    Path(__file__).with_name("banditbench-2.1.0.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
