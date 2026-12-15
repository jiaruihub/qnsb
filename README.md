# Non-Stationary Quantum Bandits under a Variation Budget

Jiarui Hu, Sourav Chakraborty and Lijun Chen · AAAI 2027

**[Full paper with Appendices A–K](https://jiaruihub.github.io/qnsb/full.pdf)** · [AAAI paper](manuscript/camera-ready.pdf) · [LaTeX source](manuscript/) · [Experiment protocols](docs/EXPERIMENTS.md) · [Results](docs/RESULTS.md)

A bandit learner repeatedly chooses among several options, or *arms*, and sees the reward only for the arm it chooses. If the rewards change, how long should it keep using what it has learned?

A quantum algorithm can estimate an arm’s mean reward by querying it many times in one computation. A longer computation can improve precision, but the mean can change before the estimate is ready. We study when to restart the learner and how much the cost of each estimate matters.

[![Figure 2. Regret versus the variation budget and restart interval, error versus drift for one estimate, and regret relative to random play as the horizon grows.](figures/fig2_camera_ready.png)](figures/fig2_camera_ready.pdf)

**Reading Figure 2.** Panels (a), (b) and (d) use an idealized query cost for the quantum learner. Panel (c) simulates a single quantum estimate using exact circuit output probabilities. At a billion rounds in panel (d), the quantum learner incurs 40% and 56% of discounted UCB’s regret at the two budgets. That advantage disappears if estimates cost about 11 and 7 times as much, respectively. The circuits in panel (c) require 57–126 times the idealized cost. The long-horizon comparison therefore depends on the cost model. [See the numerical results](docs/RESULTS.md).

## Reproduce Figure 2

The saved data are included. You can rebuild the plots without a quantum computer, a cluster or a new simulation.

Use Python 3.10 or newer. We tested with Python 3.12. Install the Cairo library for PDF export (`brew install cairo` on macOS or `sudo apt install libcairo2` on Debian or Ubuntu).

```bash
git clone https://github.com/jiaruihub/qnsb.git
cd qnsb
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test,figures]"
python -m pytest -q
python experiments/fig2_camera_ready.py
```

The last command writes [Figure 2](figures/fig2_camera_ready.pdf) and [Figure S2](figures/appendix_arm_sweep.pdf), each with a PNG preview. The test suite includes saved [independent reference results](tests/reference/) for the quantum circuits. One test compares selected rows of the original scaling study bit for bit on Apple silicon. Other platforms can differ in the last digits.

## Find a figure or experiment

Run `make figures` to regenerate all eight experimental plots and the accompanying summaries from the archived data. The table gives individual commands to run from the project root.

| Figure | What changes | Command using saved data |
|---|---|---|
| [2](figures/fig2_camera_ready.pdf), [S2](figures/appendix_arm_sweep.pdf) | Budget, window, drift per query, horizon and number of arms | `python experiments/fig2_camera_ready.py` |
| [S3](figures/x1_refinement.pdf) | Refinement levels and estimation costs (X1) | `python experiments/x1_analyze.py` |
| [S4](figures/appendix_window_time.pdf) | Restart interval and length of a single estimate (X6) | `python experiments/fig_appendix_window_time.py` |
| [S5](figures/x3_drift_qae.pdf) | Timing and magnitude of drift (X3) | `python experiments/x3_drift_qae.py --plot-only` |
| [S6](figures/x4_gate_noise.pdf) | Gate noise and circuit size (X4) | `python experiments/x4_gate_noise.py --analyze` |
| [S7](figures/x2_baselines.pdf) | Tuned classical baselines (X2) | `python experiments/x2_analyze.py` |
| [S8](figures/x2h_horizon.pdf) | Horizon and cost of quantum estimation (X2H) | `python experiments/x2h_analyze.py` |

The [experiment guide](docs/EXPERIMENTS.md) maps each plot and table to its parameters, seeds and tuning procedure. The [results guide](docs/RESULTS.md) separates measurements from extrapolations. Figures 1 and S1 are drawn in [TikZ](manuscript/figures/).

## Run the simulations

For a short trial, run the original grid with four trials per setting. This writes a separate file and preserves the data used in the paper.

```bash
python experiments/x1_refinement.py --runs base --trials 4 --workers 2 --out x1_quick.csv
```

Full runs can replace saved results. Use a separate checkout to compare new runs against the archived data. For X2H, X4 and X6, the `.partial.csv` files contain the completed runs. These scripts resume by skipping finished jobs. To start fresh, set `QNSB_RESULTS` to an empty directory for those three scripts.

<details>
<summary>Commands for the full runs</summary>

```bash
# The original budget, arm and window trials, and a check of regret accounting
python legacy/experiments/run_scaling_sweeps.py
python legacy/simulation/run_coh.py
python experiments/check_accounting.py

# Refinement, including a failure probability that decreases with the horizon
python experiments/x1_refinement.py
python experiments/x1_refinement.py --trials 40 --runs horizon_delta --out x1_runs_delta.csv

# Tuned baselines on two families of changing rewards
python experiments/x2_baselines.py
python experiments/x2_baselines.py --family switch
python experiments/x2_analyze.py --family switch

# Within-estimate drift, gate noise and the long-horizon comparison
python experiments/x3_drift_qae.py
python experiments/x6_request_accuracy.py
python experiments/x4_gate_noise.py
python experiments/x2_horizon.py
```

X2H and X4 used about 82 and 44 CPU core-hours, respectively. The [Alpine instructions](alpine/README.md) cover the Slurm jobs. Both scripts accept `--smoke` for a small local run. Run `make figures` to analyze the completed data. Compare results by setting and trial, since row order and elapsed time can vary.

</details>

## Repository guide

| Directory | Contents |
|---|---|
| [qnsb/](qnsb/) | Restart algorithms, classical baselines, quantum estimators and circuit simulators |
| [experiments/](experiments/) | Drivers, analyses and plotting scripts |
| [results/](results/) | Experiment tables, resumable runs and summaries |
| [figures/](figures/) | Vector PDFs and PNG previews |
| [tests/](tests/) | Numerical checks, reference data and reproducibility tests |
| [legacy/](legacy/) | Original submission code, including the scaling trials and window data used by current plots |
| [manuscript/](manuscript/) | Shared LaTeX source, figure inputs, PDF builds and packaging scripts |

Run `make paper` to build and check both PDFs using the saved manuscript figures. See [manuscript/README.md](manuscript/README.md) for requirements and instructions for updating the draft.

The [v1.0.0 snapshot](https://github.com/jiaruihub/qnsb/tree/v1.0.0) preserves both papers, the code and the data together. For offline reading, open [full.pdf](full.pdf) in the repository root.

## Citation

```bibtex
@inproceedings{hu2027nonstationary,
  title     = {Non-Stationary Quantum Bandits under a Variation Budget},
  author    = {Hu, Jiarui and Chakraborty, Sourav and Chen, Lijun},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

The [MIT license](LICENSE) covers the software. The manuscript and AAAI template retain their respective copyright notices.
