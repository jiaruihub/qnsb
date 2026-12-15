# Experiment protocols

The paper studies two questions. How does restarting affect regret when rewards change over time? How accurately can a quantum circuit estimate a mean that changes during the computation? The first set of experiments uses a simplified model for the number of queries per estimate. The second simulates the circuits for a single estimate, which we call a *request*.

See [Results](RESULTS.md) for the numerical findings and the [README](../README.md) for commands. Paths below are relative to the repository root. Figures and tables with an S prefix appear in [the full paper](../full.pdf).

| Paper | Experiment | What varies |
|---|---|---|
| Figures 2(a), 2(b) and S2, Table S1 | Budget, window and arm sweeps | Variation budget, restart interval and number of arms |
| Figure S3, Table S2 | X1 | Refinement rule, estimation cost, horizon and failure probability |
| Figure S4(a) | Exploratory window sweep | Restart interval for a UCB surrogate |
| Figures 2(c) and S4(b), Table S3 | X6 | Drift per query and request length |
| Figure S5, Table S4 | X3 | Amount and timing of drift within a request |
| Figure S6, Tables S5–S7 | X4 | Gate noise and circuit size |
| Figure S7, Table S8 | X2 | Method and window on the budget and arm sweeps |
| Figures 2(d) and S8, Table S9 | X2H | Horizon when the best arm switches |

We describe how preliminary runs informed the experimental design. All reported results use the final settings. We checked X2H and X4 on reduced grids before the full runs.

## Budget, arm and window sweeps

At horizon T = 10⁶, each arm has σ_k = 0.25. In the **leader-swap family**, the means of arms 0 and 1 follow triangular waves with opposite phases and extremes ½ ± A. Each remaining arm has constant mean ½ − A/2. We draw A = 0.15 + 0.20·g with g uniform on [0.35, 1]. We choose the period so that the realized variation after rounding is within 1.2% of V_T.

| Sweep | Fixed settings | Grid |
|---|---|---|
| Budget | K = 8 | V_T ∈ {30, 60, 120, 250, 500, 1000, 2000, 4000} |
| Arms | V_T = 100 | K ∈ {4, 8, 16, 32, 64, 128, 256, 512} |
| Window | K = 8, V_T ∈ {30, 100, 300, 1000} | w/w∗ ∈ {1/8, 1/4, 1/2, 1, 2, 4, 8} |

In the budget and arm sweeps, the quantum learner restarts every 2w∗ rounds, where w∗ = √(Q_σ T/V_T) and Q_σ = K + ‖σ‖₁. The classical learner uses its theoretical window. X2 tunes both windows. We run 120 trials at each point and report medians and 10th–90th percentiles.

**Surrogate estimates.** The two learners in `qnsb/surrogate.py` use the same elimination rule. At resolution ε, a quantum estimate costs ⌈max{1, σ/ε}·c⌉ rounds and a classical estimate costs ⌈max{1, (σ/ε)²}·c⌉ rounds. Panels (a), (b) and (d) of Figure 2 use the idealized multiplier c = 1 (`Lcost`) for both surrogates. The simulator adds noise clipped to ±ε to the block-start means, expressed relative to the best arm. With probability δ/(K·maxlevels) it replaces an estimate with a uniform draw on [−1, 1] to model failure.

**Seeds.** For the three original sweeps, `qnsb/fig2.py` adds offsets for trial and parameter values to seed 20260728. X1 reuses these seeds. X2 and X2H use `numpy.random.SeedSequence` with the roots listed below. Their development paths for tuning and test paths for evaluation use separate seeds.

**Exploratory window sweep.** Figure S4(a) uses a separate UCB surrogate with T = 10⁸, K = 4, σ = ½ and V_T = T^β for β ∈ {0.2, 0.3, 0.4, 0.5}. We normalize median regret over four trials by the smallest median for each β. Figure 2(b) uses restarted elimination.

## X1: refinement diagnostics (`experiments/x1_refinement.py`)

**Question.** Do the learners complete fewer refinement levels as the budget or number of arms grows? We test whether early stopping helps explain the steep slopes at T = 10⁶.

**Runs.** Each configuration covers the budget and arm sweeps under both cost models. We use 120 trials unless indicated. The `base` run reproduces Figure 2(a) and Figure S2.

| Run | Setting |
|---|---|
| `base` | T = 10⁶, δ = 0.02 and c = 1 |
| `sqrt2` | Divide the resolution by √2 at each step instead of 2 |
| `cost3` | Triple the estimation cost (c = 3). If no level fits, choose an arm uniformly at random |
| `horizon` | T ∈ {10⁷, 10⁸, 10⁹} at the same V_T and K, with 40 trials at 10⁹ |
| `fixedTV` | T ∈ {10⁷, 10⁸} with V_T scaled by T/10⁶, keeping T/V_T and the windows equal to those in `base` |
| `horizon_delta` | Repeat the horizon runs with δ = 0.02·10⁶/T and 40 trials |

**Measurements.** For each block we record the number of completed levels, final resolution, number of arms left, rounds spent on the chosen arm, its gap and the regret from estimation and commitment separately. The stopping reasons distinguish a sole survivor, the accuracy floor and too little time for the next level.

**Slopes.** As in Tables S1 and S2, we fit a log–log slope to each trial and report the median and 2.5th–97.5th percentiles. The analysis also computes the slope of the median curve.

**Pilot checks.** Every block in the base runs completed at least one level, so removing the initial estimate used when no level fits would have left every decision unchanged. We tested `cost3` to vary the number of levels instead. In two pilot trials at T ≥ 10⁸, commitment regret grew with T but changed little with V_T or K. At T = 10⁷ and V_T = 30, lowering δ from 0.02 to 0.002 cut commitment regret from 2,315 to 24 in one run. We added `horizon_delta` to test this effect across the grid.

## X2: tuned baselines under matched budgets (`experiments/x2_baselines.py`)

**Methods.** Each method has one tuned parameter.

| Method | Data | Tuned parameter |
|---|---|---|
| quantum surrogate, c ∈ {1, 2, 4, …, 128} | surrogate | window |
| classical surrogate (Figure 2's matched learner, c = 1) | surrogate | window |
| SE-restart | actual rewards | restart period |
| SW-UCB | actual rewards | sliding window |
| D-UCB | actual rewards | effective memory 1/(1 − γ) |
| Rexp3 | actual rewards | batch |

The four methods that use sampled rewards are implemented in `qnsb/baselines.py`.

**Rewards.**
- Methods that sample rewards observe Y = μ_{k,t} ± σ_k. A fixed hash of (seed, k, t) chooses the sign, so pulling the same arm in the same round gives the same draw across methods.
- Rexp3 receives (Y + σ_max)/(1 + 2σ_max) ∈ [0, 1].
- The UCB padding uses B = 2σ_max and ξ = 0.6.
- SE-restart draws up to ⌈L·max{1, (σ/ε_r)²}⌉ samples per arm per level with L = 2 log(2/0.05). It skips a level if too few rounds remain in the block.

**Nominal scales.**

| Method | Nominal window |
|---|---|
| quantum surrogate | w∗ = √(Q_σ T/V_T) |
| classical surrogate, SE-restart | (‖σ‖₂ T/(2V_T))^{2/3} |
| SW-UCB, D-UCB, Rexp3 | (K log K)^{1/3} (T/V_T)^{2/3} |

**Window grid.** Multipliers {2^j : j = −3, …, 10}, times the nominal scale, plus w = T. Windows are rounded, clipped to [1, T] and deduplicated.

**Selection.** At each grid point we use 20 development paths (root 2026102901). We choose the window with the lowest mean regret, breaking ties in favor of the smaller window. We select the best baseline among the four methods that sample rewards using the same development paths. We write the choices to `results/x2/x2_selected*.csv` before drawing any test paths.

**Test.** Each grid point uses 120 fresh paths (root 2026102902), paired across methods. We evaluate each method at its selected and nominal windows. We also run the quantum surrogate at 2w∗, as in Figure 2(a).

**Regret.** We compute each method's regret against the best arm in each round using the sequence of actions it took. The surrogates use `simulate_restart_timeline`.

**Reported measures.** We report ratios of mean regret with 95% paired bootstrap intervals (root 2026102903). The break-even cost c∗ is the multiplier at which the tuned quantum surrogate matches the best tuned baseline. We interpolate in log cost and log regret.

**Cost comparison.** For σ = ¼, the reference planner for amplitude estimation gives the following approximate multiples of the surrogate's ⌈σ/ε⌉ cost at target failure probability α. X6 separately measures the best designs on a grid at σ = ½.

| α | Cost multiplier |
|---|---|
| 0.1 | about 220 |
| 0.01 | about 475 |
| 2.5·10⁻⁴ (the surrogate's per-estimate failure rate at K = 8) | about 860 |

For a sample mean, Hoeffding's inequality gives a multiplier of 2 log(2/α) on (σ/ε)², about 18 at α = 2.5·10⁻⁴.

**Switching-leader family.** On a pilot path in the leader-swap family, UCB tracked the two changing arms even when it retained every observation. Their long-run means coincide. We added `--family switch` to test what happens when the best arm changes unpredictably. The construction in `surrogate.make_switching` follows the classical lower bound. Each arm has mean ½ except the leader, whose mean is ½ + gap, with gap = (K σ² V_T/T)^{1/3}. Every gap·T/V_T rounds, a different arm chosen uniformly at random takes the lead. We checked one development path at K = 64 before the full study. Both families use the same selection and evaluation rules with separate seeds.

**Figure S7.** After the runs, we chose to plot ratios of mean regret because c∗ was below 1 at 15 of 16 points on the leader-swap family. The lower panels compare the classical surrogate and the quantum surrogate at c = 1, 8 and 128 with the best tuned baseline. The summary tables still give c∗ at every point.

## X2H: horizon sweep on the lower-bound family (`experiments/x2_horizon.py`)

**Question.** How does regret relative to uniform random play change with the horizon? On the switching-leader family the classical lower bound and the regret of random play both scale as (K V_T)^{1/3} T^{2/3}. The quantum rate Õ(√(K V_T T)) predicts a relative regret that falls as T^{−1/6} for fixed K and V_T.

**Grid.** We use the switching-leader family from X2, T ∈ {10⁶, 10⁷, 10⁸, 10⁹}, V_T ∈ {30, 250}, K = 8 and σ = ¼.

**Methods and evaluation.** We follow X2 with the following settings.

- We compare the quantum surrogate at c ∈ {1, 2, 4, …, 1024} with the classical surrogate, SE-restart, SW-UCB, D-UCB and Rexp3.
- We test windows of 2^j times each method's nominal length at that T, with j = −3, …, 10, and include w = T.
- Both surrogates use δ = 0.02 at every T. The cost model omits the log(1/δ) factor.
- We use 20 development paths (root 2026120601) to select the window with the lowest mean regret. Ties go to the smaller window. We record all choices before drawing the test paths.
- We evaluate each method at its selected and nominal window on 60 fresh paths per point (root 2026120602).

**Normalization.** We divide regret by the expected regret of uniform random play on the same path. A ratio of 1 means that the method matches random play.

**Reported measures.** The analysis in `experiments/x2h_analyze.py` reports relative regret for every method, the break-even cost c∗ and the ratio of quantum regret (c = 1) to that of the best classical method, with a 95% paired bootstrap interval (root 2026120603). Here the best classical method may be the classical surrogate or any of the four methods that sample rewards, whichever has the lowest mean regret on the development paths. We also report the slope of log(relative regret) against log T with a bootstrap interval (root 2026120604).

**Runtime and resumption.** The full run with `alpine/x2_horizon.sbatch` took 1 h 44 min (82.2 CPU core-hours) on one 64-core Alpine node. Each completed job appends its rows to the results file. On resumption, `qnsb/rowlog.py` skips completed jobs, removes a truncated final line and counts repeated rows once.

**Memory use.** At T = 10⁹, storing both the action and reward for every pull in a sliding window took about 4 GB per process at 16 bytes per round. SW-UCB now stores only actions (one byte each for K ≤ 256) and regenerates each discarded reward from its hash. All 98 X2 runs repeated to check this change matched bit for bit.

## X3: amplitude estimation under drift (`experiments/x3_drift_qae.py`)

**Setup.**
- Two-point rewards {½ − σ, ½ + σ} with σ = ½.
- Each request returns the median of R = 15 estimates, called votes. The reference planner gives the following grid sizes M for target failure probability α = 0.01.

| ε | M |
|---|---|
| 1/8 | 64 |
| 1/16 | 128 |
| 1/32 | 256 |

- The mean path spans the whole request (every vote) with total variation D, from c − D/2 to c + D/2. Path shapes: ramp, 16-step staircase, and single jumps at 1/8, 3/8, 5/8 and 7/8 of the request.
- D/ε ranges from 0 to 4.
- Oracles: the canonical (Givens) completion of Proposition 1, and the qubit (Ry) completion.

**Output distribution.** We evolve the phase and reward registers using one oracle call per round. A Poisson–binomial recursion gives the exact distribution of the median of R votes.

**Validation** (`tests/test_qae_drift.py`).
- With no drift, the law equals the textbook Fejér-kernel law to 10⁻¹².
- For the qubit completion under drift, it equals a closed form to 10⁻¹².
- The legacy completion check is reproduced.
- A chi-square test compares the exact distribution with 6,000 seeded draws from an independent sampler saved in `tests/reference/banditbench-2.1.0.json`.

**Choice of centers.** A pilot run at c = ½ placed the phase exactly on the phase-estimation grid for every M. That made the stationary estimate exact and understated the probability of failure at small drift rates. We therefore report the worst case over 17 centers in [0.3, 0.7] and all six paths.

## X4: gate-level amplitude estimation under drift and noise (`experiments/x4_gate_noise.py`)

**Question.** How often does a compiled circuit exceed the error bound in Lemma 2? We simulate individual gates to check the noiseless calculation in X3 and measure the effect of depolarizing noise.

**Circuit** (`qnsb/circuit.py`).
- We compile each vote into the gates {rz, sx, x, cx}.
- The oracle is time-indexed: each call uses the mean of its own round, and the Grover iterate between calls t and t + 1 is O_{t+1} Z O_t† Z with the qubit (Ry) completion.
- A vote with M phase points makes 2M − 1 oracle calls, followed by the inverse QFT.

**Noise models.**
- Per gate: a two-qubit depolarizing channel with rate p2 after every CX, and a one-qubit channel with p1 = p2/10 after every one-qubit gate.
- Per oracle: a one-qubit depolarizing channel with rate p on the reward qubit after every oracle call.
- Measurement is ideal.

**Request sizes.** We use σ = ½, target failure probability α = 0.01 and R = 15 votes.

| ε | M | oracle calls per request |
|---|---|---|
| 1/4 | 32 | 945 |
| 1/8 | 64 | 1905 |
| 1/16 | 128 | 3825 |
| 1/32 | 256 | 7665 |

**Paths.** The mean changes by D over the request. We test a ramp and a single jump after 3/8 or 5/8 of the rounds, with centers c ∈ {0.30, 0.35, 0.40, 0.45, 0.55, 0.60, 0.65, 0.70}. We exclude ½ because the phase lies exactly on the grid there, as described in X3.

**Studies.**
- **A, drift and noise.** We test ε ∈ {1/8, 1/16, 1/32}, D/ε ∈ {0, ¼, 1, 2, 4}, p2 ∈ {0, 3·10⁻⁵, 10⁻⁴, 3·10⁻⁴, 10⁻³}.
- **B, noise threshold.** On stationary requests (D = 0), we test ε ∈ {1/4, …, 1/32} under two separate noise models.
  - per gate, p2 ∈ {10⁻⁵, 2·10⁻⁵, 5·10⁻⁵, 10⁻⁴, 2·10⁻⁴, 5·10⁻⁴, 10⁻³, 2·10⁻³, 5·10⁻³, 10⁻²}.
  - separately, per oracle, p ∈ {10⁻⁴, 3·10⁻⁴, 10⁻³, 3·10⁻³, 10⁻², 3·10⁻², 10⁻¹}.
- **Resources** per vote (qubits, oracle calls, compiled gates, CX, depth) for M = 8, …, 4096.

**Output distribution.** We use a state vector without noise and a density matrix with noise. The votes run on consecutive rounds and are measured independently, so their distributions determine the distribution of the median. We report worst cases over paths and centers for a full request and for its first vote.

- `fail_lemma2` is the probability that the estimate falls outside [min_t μ_t − ε, max_t μ_t + ε] for these monotone paths.
- `fail_avg` is the probability that |μ̂ − average mean| > ε.
- `mae_avg` is the expected absolute error relative to the average mean.
- `tv_ideal` measures total variation distance from the noiseless distribution of the same request.

**Validation** (`tests/test_circuit.py`).
- Without noise, the gate-level law equals X3's exact drifting law to 10⁻¹¹ for m = 2, …, 6.
- The density-matrix and statevector paths agree.
- Both depolarizing channels preserve trace, Hermiticity and positivity, and full depolarization gives the uniform marginal.
- Tests against the saved reference data compare the gate list, depth and CX count with an independent circuit builder for m = 3 and 4. They compare output distributions to 10⁻¹⁰ with an independent simulator in three cases. These cover no noise, per-gate noise (p2 = 0.01, p1 = 0.001) and per-oracle noise (0.05).

**Runtime.** The full run with `alpine/x4_gate_noise.sbatch` took 42.5 min (44.4 CPU core-hours) on a node with two 32-core AMD EPYC 7543 processors. As in X2H, an interrupted run resumes from the saved rows.

## X6: accuracy of one estimation request under drift (`experiments/x6_request_accuracy.py`)

**Question.** Longer requests reduce sampling error but allow more time for drift. Figure 2(c) asks how accurately amplitude estimation and classical sampling can estimate a changing mean. Figure S4(b) shows how long the best requests take.

**Setup.**
- Two-point rewards, σ = ½. The mean rises at v per oracle call, μ_t = μ₀ + v·t, with one call per round.
- Drift rates v = 10⁻³, …, 10⁻⁹ in quarter decades (25 rates).
- Starting means μ₀ ∈ {0.25, 0.26, …, 0.50} (26 values), the lower half of Proposition 1's band |μ − ½| ≤ σ/2, drifting upward.
- Error of a request: the 99% quantile (α = 0.01) of max_t |μ̂ − μ_t| over its rounds, the quantity Lemma 2 bounds. No estimator does better than v(L − 1)/2 on it.
- Each design's error is its worst case over μ₀. Each side then takes its best design at each rate.

**Designs.**
- **Quantum.** We use canonical amplitude estimation with the qubit (Ry) completion, M = 2^m for m = 2, …, 18, and the median of R ∈ {1, 3, …, 21} votes on consecutive rounds. A request makes L = R(2M − 1) calls.
- **Classical.** We average n draws, with n on an eighth-octave grid.
- **Range.** Designs are evaluated in order of length. They stop once the drift floor v(L − 1)/2 exceeds 10 times the best error so far, because such designs can't be best and fall outside the figure. They also stop once v(L − 1) > 0.45, which keeps every mean in [0, 1].

**Output distributions.** We compute the quantum distribution exactly and use a tail approximation for long classical requests.
- **Quantum.** The qubit completion's Grover iterates commute, so a vote's law under any drift has a closed form in the angle sums of its calls (X3's `ry_vote_law_closed`). `qnsb/request_accuracy.py` evaluates it in vectorized form. One request law at M = 2¹⁸ takes 0.3 s.
- **Classical.** The Poisson–binomial law is exact up to n = 4096. Beyond that it comes from an Edgeworth expansion (skewness, kurtosis and squared-skewness terms, continuity correction) with the ramp's exact cumulants.

**Validation** (`tests/test_request_accuracy.py`).
- The vectorized vote law equals X3's closed form (m = 2, …, 8) and the state-vector simulation (m = 3, 4, 5) to 10⁻¹⁰.
- The vectorized median law equals X3's recursion.
- The Poisson–binomial recursion equals enumeration, and the ramp cumulants equal direct sums.
- The Edgeworth quantile equals the exact one within one lattice step at n = 4096.
- Without drift, the classical error is the normal quantile and the quantum error falls like 1/M.
- No request beats the drift floor v(L − 1)/2.

**Worst case over starting means.** On five designs, a scan of 2001 starting means found worst cases at most 2% above the 26-point worst case.

**Runtime.** The full run took 21 s with eight worker processes on the M4 Pro (about 2.5 core-minutes).

**Choice of starting means.** In a two-mean pilot, alignment with the phase-estimation grid distorted the quantum error curve. We expanded the grid to 26 starting means and report the worst case. The quick check uses 0.31, 0.37 and 0.43 to avoid grid alignment.

## Accounting check (`experiments/check_accounting.py`)

For the budget and arm sweeps in Figure 2(a) and Figure S2, we compute regret in two ways on the same 120 trials per point. The calculation in Table S1 adds the exact drift term to learning regret computed with the gaps at the start of each block. The second calculation uses the timing of each action and the best arm at each round. The [results](RESULTS.md) show how the choice affects the fitted slopes.
