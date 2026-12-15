# Original submission code

This directory preserves the Python code, results and figures from the original submission. Start with the [current experiments](../README.md) to reproduce the paper. The current plots use two datasets from this archive.

| Data | Generator | Used in |
|---|---|---|
| [Scaling trials](experiments/results/scaling_sweeps_raw.csv) | [run_scaling_sweeps.py](experiments/run_scaling_sweeps.py) | Figures 2(a), 2(b) and S2 and the regression tests |
| [Window sweep](simulation/results/coh_cache_v2.json) | [run_coh.py](simulation/run_coh.py) | The exploratory UCB simulation in Figure S4(a) |

The current [restart simulator](../qnsb/surrogate.py) extends [the original implementation](experiments/qnsb.py). The [tests](../tests/test_reproduce_fig2.py) check selected trials against the saved scaling results. The [drift tests](../tests/test_qae_drift.py) also reproduce the [alternating oracle example](qae_alternating_completion.py).

The other files document earlier work. In particular, E1, E2, E3 and E5 in [experiments/](experiments/) illustrate theoretical regret formulas. The parameter sweeps in the paper simulate the learner’s decisions directly. The separate [simulation/](simulation/) directory describes the exploratory high-horizon runs.
