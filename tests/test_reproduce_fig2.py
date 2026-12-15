"""The ported surrogate reproduces the submitted Figure 2 data bit for bit."""

import csv
import os

import numpy as np
import pytest

from qnsb import fig2

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "legacy", "experiments", "results", "scaling_sweeps_raw.csv")


def _rows():
    with open(RAW, newline="") as f:
        return list(csv.DictReader(f))


@pytest.mark.parametrize("stride", [37])
def test_submitted_rows_reproduce_exactly(stride):
    rows = _rows()
    assert len(rows) == 7200
    for r in rows[::stride]:
        out = fig2.run_point(r["experiment"], float(r["value"]), int(r["trial"]),
                             r["profile"], r["mode"])
        for key in ("total", "learning", "drift", "realized_V_T", "w", "gap_scale"):
            assert float(r[key]) == out[key], (r, key, out[key])


def test_diagnostics_do_not_change_the_draws():
    a = fig2.run_point("arms", 64.0, 3, "", "quantum")
    b = fig2.run_point("arms", 64.0, 3, "", "quantum", diagnostics=True)
    assert a["total"] == b["total"]
    d = b["diag"]
    assert np.all(d["used"] <= b["w"] + 1e-9)
    assert np.all((d["reason"] >= 0) & (d["reason"] <= 3))


def test_timeline_close_to_decomposition():
    out = fig2.run_point("budget", 500.0, 0, "", "quantum", timeline=True)
    rel = abs(out["total"] - out["decomposition_total"]) / out["decomposition_total"]
    assert rel < 0.25
