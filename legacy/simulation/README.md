# High-horizon algorithmic simulation

`run_nsq.py` evaluates an exploratory radius-halving UCB restart surrogate
through `T = 10^9` for `V_T = T^beta`, with quantum and classical estimator
ledgers on the same seeded drifting instances. Each point contains 12 genuine,
paired trials. This diagnostic is not used in the paper: after exact integration,
atomic block-budget checks, and correction of the classical restart scale, it
does not show a persistent quantum advantage across the full horizon range.

The cache is resumable after every trial:

```bash
python3 run_nsq.py
```

Outputs:

- `results/nsq_cache_v2.json`: complete corrected cached simulation state;
- `results/nsq_regret_vs_T_raw.csv`: one row per real trial;
- `figures/nsq_sim.pdf` and `.png`: diagnostic figure retained only in the code package;
  it is not used in the paper or supplement.

At `beta = 0.5`, the median fitted exponents are 0.833 (quantum) and 0.808
(classical), and the classical/quantum regret ratio changes from 1.06 at `10^6`
to 0.87 at `10^9`. At `beta = 0.2`, the ratio changes from 1.52 to 0.94.
The balanced leader-swap parameter study in
`../experiments/run_scaling_sweeps.py` is the reported scaling check.

`run_coh.py` performs the supplementary restart-window sweep with four genuine
trials per point. Its corrected cache is `results/coh_cache_v2.json`; no
synthetic uncertainty expansion is used.
