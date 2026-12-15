# Results

The [experiment protocols](EXPERIMENTS.md) give the settings, seeds and a map from each paper figure and table to its experiment. See the [README](../README.md) for commands. All paths below are relative to the repository root.

## Main findings

**Budget and window sweeps, Figure 2(a–b).** At T = 10⁶, the quantum learner has lower median regret at every tested budget under the idealized query costs. The best window is 2w∗ or 4w∗ at each of the four budgets. The arm sweep in Figure S2 shows that the gap between the medians nearly disappears at K = 512.

**Refinement and horizon, X1.** The quantum slopes at T = 10⁶ are 0.583 in the budget V_T and 0.631 in the arm count K. The share of regret due to drift rises from 8% to 54% across budgets and from 11% to 47% across arm counts. The learner completes fewer refinement levels, and at K = 512 it commits to a suboptimal arm in 42% of blocks. With the failure probability proportional to 1/T, the two slopes fall to 0.507 and 0.556 at T = 10⁹. These slopes describe the tested instances at finite horizons.

**Tuned baselines, X2.** Across most of the budget and arm sweeps, classical restarted elimination incurs 1.4–1.8 times the regret of its quantum counterpart when both windows are tuned. The better of discounted and sliding-window UCB nearly ties the quantum learner at V_T = 30 and has lower regret elsewhere. Both UCB methods rarely sample the static arms once they identify them.

**A single estimate, Figure 2(c) and X6.** As the mean changes by v per call, the smallest error at 99% confidence scales as v^0.498 for amplitude estimation and v^0.333 for sampling. The best quantum request length scales as v^−0.515. Canonical amplitude estimation needs 57–126 times the idealized quantum query cost. Sampling needs 12–17 times the idealized classical cost. For σ = ½, amplitude estimation is more accurate below v ≈ 10⁻⁴ per call.

**Switching best arm, Figure 2(d) and X2H.** We divide each method's regret by the expected regret of uniform random play on the same path. As T grows from 10⁶ to 10⁹, this fraction stays nearly constant for every tuned classical method. It falls for the quantum surrogate, with log–log slopes −0.120 at V_T = 30 and −0.105 at V_T = 250. At T = 10⁹ its regret is 0.40 and 0.56 times that of discounted UCB, the best classical method tested. The advantage disappears at 11.4 and 6.8 times the idealized quantum cost, both below the multipliers measured in X6.

**Drift and noise, X3 and X4.** We measure how often the error exceeds ε + D in any round of one estimation request, where D is the total variation during that request. The target failure probability is 0.01. For the noiseless paths in X3, the worst probability was below 5·10⁻⁷ at all tested drift levels up to D = 4ε. In the gate-level study with depolarizing noise, the largest probability was 2.4·10⁻³ on the drift-and-noise grid. Doubling the circuit length roughly halved the tolerable gate error rate.

## Reproducing the budget, arm and window sweeps

The three original sweeps now appear in Figure 2(a) for the budget, Figure S2 for the number of arms and Figure 2(b) for the window. The original seeds reproduce the 7,200 rows of `legacy/experiments/results/scaling_sweeps_raw.csv` with the software versions below. The original run used NumPy 2.5.1. The test in `tests/test_reproduce_fig2.py` checks selected rows against `qnsb.fig2`.

For the budget and arm sweeps, we fit a log–log slope to each trial and report the median. Brackets in the slope tables give the 2.5th–97.5th percentiles across trials. We label bootstrap confidence intervals separately.

**Regret accounting.** The calculation in Table S1 adds the exact cost of tracking the best arm at the start of each block to learning regret computed with the gaps at the start of that block. The check in `experiments/check_accounting.py` uses the same actions and computes regret against the best arm at the time of each action. The full results are in `results/checks/accounting.md`.

| Sweep | Learner | Exact / block-start regret, median (min, max) | Slope, block-start gaps | Slope, exact |
|---|---|---|---|---|
| V_T | quantum | 0.999 (0.974, 1.000) | 0.583 [0.567, 0.594] | 0.579 [0.564, 0.590] |
| V_T | classical | 1.000 (0.991, 1.001) | 0.334 [0.296, 0.367] | 0.332 [0.294, 0.366] |
| K | quantum | 0.999 (0.863, 1.002) | 0.631 [0.615, 0.645] | 0.611 [0.597, 0.624] |
| K | classical | 0.999 (0.986, 1.000) | 0.343 [0.308, 0.380] | 0.340 [0.304, 0.378] |

The two calculations differ most at K = 512, where the median exact regret is 14% lower. Using the gaps at the time of each action changes the quantum K slope by 0.020 (0.631 to 0.611). The other three slopes change by at most 0.004.

## Figures in the paper

Run `python experiments/fig2_camera_ready.py` to produce [Figure 2](../figures/fig2_camera_ready.pdf) and [Figure S2](../figures/appendix_arm_sweep.pdf). Figure 2 combines the budget and window sweeps with request accuracy from X6 and the horizon sweep from X2H. In the original three-panel figure, the arm sweep was panel (b) and the window sweep was panel (c). The arm sweep now appears separately as Figure S2.

**Exploratory window sweep.** Figure S4(a) uses a different learner, a UCB surrogate. The script `experiments/fig_appendix_window_time.py` reads `legacy/simulation/results/coh_cache_v2.json` and plots regret relative to the minimum median at each budget. The minima occur at w/w∗ = 2.3, 1.9, 4.7 and 2.9 for β = 0.2, 0.3, 0.4 and 0.5. At β = 0.2 the best tested window is the largest, so a longer window might improve the result. Figure S4(b) shows request length in X6.

## X1: refinement diagnostics

The script `experiments/x1_refinement.py` runs both cost models on the budget and arm sweeps with the original seeds. Each configuration uses 120 trials, except at T = 10⁹ and in the runs with δ proportional to 1/T, which use 40. The analysis in `experiments/x1_analyze.py` produces `results/x1/x1_summary.md` and `figures/x1_refinement.pdf` (Figure S3). Table S2 reports the fitted slopes.

### Slopes

| run | V_T, quantum | V_T, classical | K, quantum | K, classical |
|---|---|---|---|---|
| base, T = 10⁶ | 0.583 [0.567, 0.594] | 0.334 [0.296, 0.367] | 0.631 [0.615, 0.645] | 0.343 [0.308, 0.380] |
| ladder ratio √2 | 0.564 [0.556, 0.575] | 0.307 [0.267, 0.349] | 0.592 [0.583, 0.600] | 0.311 [0.274, 0.346] |
| estimation cost × 3 | 0.451 [0.444, 0.458] | 0.208 [0.167, 0.251] | 0.529 [0.516, 0.541] | 0.246 [0.205, 0.285] |
| T = 10⁷, V_T × 10 | 0.578 [0.570, 0.587] | 0.325 [0.285, 0.361] | 0.634 [0.624, 0.643] | 0.344 [0.308, 0.379] |
| T = 10⁸, V_T × 100 | 0.581 [0.574, 0.589] | 0.328 [0.292, 0.362] | 0.629 [0.620, 0.638] | 0.343 [0.307, 0.379] |
| T = 10⁷, δ = 0.02 | 0.524 [0.506, 0.538] | 0.526 [0.483, 0.562] | 0.579 [0.567, 0.590] | 0.560 [0.519, 0.597] |
| T = 10⁸, δ = 0.02 | 0.462 [0.439, 0.483] | 0.601 [0.569, 0.646] | 0.514 [0.499, 0.532] | 0.635 [0.601, 0.666] |
| T = 10⁹, δ = 0.02 | 0.372 [0.358, 0.405] | 0.526 [0.497, 0.562] | 0.438 [0.422, 0.456] | 0.589 [0.549, 0.630] |
| T = 10⁷, δ = 0.002 | 0.542 [0.534, 0.549] | 0.534 [0.494, 0.567] | 0.597 [0.587, 0.604] | 0.565 [0.525, 0.596] |
| T = 10⁸, δ = 0.0002 | 0.517 [0.510, 0.520] | 0.635 [0.605, 0.685] | 0.565 [0.560, 0.570] | 0.661 [0.629, 0.702] |
| T = 10⁹, δ = 0.00002 | 0.507 [0.507, 0.509] | 0.637 [0.606, 0.689] | 0.556 [0.553, 0.558] | 0.675 [0.624, 0.723] |

### What makes the T = 10⁶ quantum slopes steep

We separate regret into three parts. Estimation regret accrues while the learner queries the active arms. Commitment regret accrues after it chooses an arm for the rest of the block. The drift term measures the cost of comparing the arm that was best at the start of the block with the best arm in each round.

| sweep | estimation slope | commitment slope | drift slope | shares at first point (est./commit/drift) | shares at last point |
|---|---|---|---|---|---|
| V_T | 0.44 | 0.47 | 0.99 | 0.87 / 0.05 / 0.08 | 0.43 / 0.03 / 0.54 |
| K | 0.40 | 0.95 | 0.97 | 0.85 / 0.04 / 0.11 | 0.23 / 0.30 / 0.47 |

**Drift term.** On the leader-swap family, a block of length w pays about (V_T/T)·w² for each leader crossing it contains. With w ∝ √(Q_σT/V_T), the total is about Q_σV_T/A, linear in both V_T and K. Here A ∈ [0.22, 0.35] is the oscillation amplitude. That is below the worst-case bound w·V_T ∝ √(Q_σV_TT) by the factor √(Q_σV_T/T)/A. At T = 10⁶ the factor grows from below 0.1 to about 0.7 across V_T and to about 0.9 across K, so the term is still climbing toward its bound, and its share grows. The measured drift slopes are 0.99 and 0.97. As T grows at fixed V_T and K, the factor shrinks. The drift share at the sweep's far end falls from 54% (10⁶) to 23% (10⁷), 9% (10⁸) and 3% (10⁹).

**Early stopping.** As V_T rises, windows get shorter. As K rises, the learner must divide each block among more arms. In both cases the accuracy floor rises and the learner completes fewer levels. The effect on commitment is strongest in the arm sweep.

| sweep | levels per block | blocks stopped by the accuracy floor | wrong commitments |
|---|---|---|---|
| V_T | 4.0 → 3.0 | 5% → 64% | 1% → 7% |
| K | 3.8 → 2.0 | 5% → 100% | 1% → 42% |

The commitment term then grows across K with slope 0.95. Across V_T its share stays at 3–5%. At T ≥ 10⁸, about four levels fit everywhere.

**Ablations.**
- **Finer resolution steps (√2).** The share of regret due to commitment at K = 512 falls from 30% to 5%. The quantum slopes fall to 0.564 and 0.592. However, the additional queries raise regret by 15–52% at every point, and the classical slopes fall by about 0.03 as well. This experiment alone cannot isolate the effect of stopping early.
- **Triple estimation cost.** Every slope flattens. At the far end of each sweep the learner completes only one level and commits to the wrong arm in 56–79% of blocks. Its regret reaches 2.6·10⁵ at V_T = 4000 and 3.6·10⁵ at K = 512, comparable to uniform random play (2.5·10⁵ for K = 8 and 2.9·10⁵ for K = 512). The fitted slopes depend on the cost constants and the range of parameters tested.

**Control.** Increasing T to 10⁷ and 10⁸ while scaling V_T by 10 and 100 keeps T/V_T fixed. Every slope stays within 0.01 of its value at T = 10⁶.

### Long horizons

With δ fixed at 0.02 per block, the probability of a failed estimate does not shrink as T grows. Commitment regret then grows roughly in proportion to T and varies little with V_T or K. The following comparison uses the 40 shared trials at the first and last points of the budget sweep.

| T | commitment regret, δ = 0.02 | δ = 0.02·10⁶/T |
|---|---|---|
| 10⁸ | 29,078 → 49,661 | 431 → 4,893 |
| 10⁹ | 303,245 → 371,858 | 42 → 2,949 |

At δ = 0.02 the quantum slopes fall below ½, reaching 0.372 for V_T and 0.438 for K at T = 10⁹. Scaling δ in proportion to 1/T, as in the theorem, brings the budget slope to 0.507 at T = 10⁹. The arm slope is 0.565 at T = 10⁸ and 0.556 at T = 10⁹. At the longest horizon the estimation term has slope 0.55, and the number of refinement levels increases slightly with K, from 3.9 to 4.2.

**Why the classical slopes increase.** At T ≥ 10⁸, estimation accounts for 98–99% of classical regret. Refinement reaches about four levels across the grid. Each restart costs a roughly fixed number of rounds per arm. Regret therefore scales with K times the number of restarts, K·T/w_cl ∝ (K V_T)^{2/3} T^{1/3}. This predicts a slope of ⅔ in both V_T and K. At T = 10⁹ the measured slopes are 0.637 and 0.675.

At T = 10⁶ the number of classical refinement levels falls from 3.6 to 2.0 across budgets and from 3.5 to 1.0 across arm counts. The lower cost of each restart partly offsets the increase in their number. This brings the slopes near ⅓. The apparent agreement with the worst-case exponent depends on the horizon and the instance family.

**Relative regret as T grows.** On this family the gaps do not shrink with T. Once refinement stops at a fixed resolution, each restart costs both learners a fixed number of rounds per arm. The classical learner restarts about T/w_cl ∝ T^{1/3} times, compared with T/w∗ ∝ T^{1/2} for the quantum learner. With the original windows and δ ∝ 1/T, we compare medians over 40 shared trials. Across the grid, fitted horizon slopes range from 0.42 to 0.48 for quantum regret and 0.36 to 0.61 for classical regret.

At V_T = 30 the classical-to-quantum regret ratio falls from 4.0 at T = 10⁶ to 1.7 at T = 10⁹. At K = 4 it falls from 3.9 to 2.2. At V_T = 4000 the ratio first rises and then falls, taking values 1.4, 4.2 and 3.3 at T = 10⁶, 10⁸ and 10⁹. At every grid point the ratio at T = 10⁹ is lower than its peak.

X2H tests the dependence on the horizon in a different family where the gaps shrink as T grows. See “Regret against the horizon” in `results/x1/x1_summary.md` for the full X1 comparison.

## X2: tuned baselines under matched budgets

The script `experiments/x2_baselines.py` generates data for both families. The analysis in `experiments/x2_analyze.py` writes `results/x2/x2_summary.md` and `results/x2/x2_summary_switch.md`, including nominal and selected windows, slopes and break-even costs. The figures are `figures/x2_baselines.pdf` (Figure S7) and `figures/x2_baselines_switch.pdf`.

At each grid point we select every method's window on 20 development paths. We evaluate the selected windows on 120 fresh test paths. All methods see the same sequence of means. Methods that sample rewards see the same draw for a given arm and round. We report ratios of mean test regret with 95% paired bootstrap intervals.

### Leader-swap family (Figure 2(a), Figure S2 and Table S8)

| point | quantum, c = 1 | best tuned baseline | quantum ÷ best [95% CI] | classical surrogate ÷ quantum | SE-restart ÷ quantum | c∗ |
|---|---|---|---|---|---|---|
| V_T = 30 | 7,256 | SW-UCB, 7,337 | 0.99 [0.97, 1.01] | 1.83 | 4.48 | 1.0 |
| V_T = 120 | 19,942 | D-UCB, 13,799 | 1.45 [1.42, 1.48] | 1.64 | 3.93 | < 1 |
| V_T = 1000 | 70,653 | D-UCB, 19,692 | 3.59 [3.55, 3.62] | 1.58 | 1.92 | < 1 |
| V_T = 4000 | 132,378 | D-UCB, 35,223 | 3.76 [3.69, 3.82] | 1.07 | 1.07 | < 1 |
| K = 4 | 9,588 | SW-UCB, 7,984 | 1.20 [1.18, 1.22] | 1.69 | 4.03 | < 1 |
| K = 16 | 28,641 | D-UCB, 15,706 | 1.82 [1.78, 1.87] | 1.70 | 4.16 | < 1 |
| K = 64 | 67,252 | D-UCB, 16,899 | 3.98 [3.87, 4.10] | 1.66 | 2.13 | < 1 |
| K = 512 | 140,662 | SW-UCB, 17,789 | 7.91 [7.84, 7.98] | 1.00 | 1.16 | < 1 |

**Matched classical learner.** Both surrogates use restarted elimination and tune their windows separately. The classical surrogate incurs 1.4–1.8 times the quantum regret from V_T = 30 to 2000 and 1.5–1.7 times from K = 4 to 128.

The ratio falls to 1.07 at V_T = 4000 and 1.00 at K ≥ 256. At those points both tuned learners restart at most once. Their regret approaches that of the best fixed arm, about 1.4·10⁵. SE-restart uses sampled rewards and sets its sample counts with Hoeffding's inequality. Its regret is 1.1–4.5 times the quantum regret.

**Tuned UCB methods.** The better of SW-UCB and D-UCB nearly ties the quantum surrogate at V_T = 30. The quantum surrogate incurs 1.1–4.0 times that method's regret across the remaining budgets and 1.2–7.9 times its regret across arm counts.

The best baseline is D-UCB at 12 points and SW-UCB at 4. At large V_T or K, several of them select no forgetting at all (window T). This family favors index policies. Its two moving arms have equal long-run means, so even a full-memory index policy switches between them near each crossing. Its K − 2 static arms are sampled rarely once identified, while a restart learner re-explores every arm in every block.

**Break-even estimation cost.** The threshold c∗ is below 1 at 15 of 16 points and equals 1.0 at V_T = 30. At c = 8, quantum regret is 3.9–8.4 times the best baseline's regret. At c = 128 the ratio is 4.0–18. For comparison, the [X2 cost calculation](EXPERIMENTS.md) gives factors of about 220–860 relative to ⌈σ/ε⌉ at the specified failure probabilities.

### Switching-leader family (the classical lower-bound construction)

**Construction.** Every arm sits at ½ except one leader at ½ + gap, with gap = (Kσ²V_T/T)^{1/3}. The leader moves to a random other arm every gap·T/V_T rounds. Those segments are 31–1474 rounds long across the grid.

**Comparison with random play.** Uniform random play incurs expected regret gap·T·(1 − 1/K). The best tuned baseline, D-UCB, reduces this by 12–20%. The quantum surrogate reduces it by 21% at V_T = 30, by 19% at K = 4 and by 2–7% at the largest budgets and arm counts.

| point | quantum ÷ best [95% CI] | classical surrogate ÷ quantum | c∗ |
|---|---|---|---|
| V_T = 30 | 0.97 [0.96, 0.97] | 1.17 | 1.2 |
| V_T = 60 | 0.99 [0.99, 1.00] | 1.16 | 1.0 |
| V_T = 120 to 4000 | 1.08–1.16 | 0.99–1.06 | < 1 |
| K = 4 | 1.01 [1.01, 1.01] | 1.13 | < 1 |
| K = 8 to 512 | 1.08–1.15 | 0.99–1.06 | < 1 |

The quantum surrogate has lower mean regret than the best tuned classical method at V_T = 30. The ratio is close to one at V_T = 60 and K = 4. At those three points the classical surrogate incurs 13–17% more regret than the quantum surrogate. At larger budgets and arm counts the two surrogates have similar regret. X2H examines how these comparisons change as the horizon grows.

## X2H: horizon sweep on the lower-bound family

The horizon sweep in Figure 2(d), Figure S8 and Table S9 covers T = 10⁶ to 10⁹, V_T ∈ {30, 250}, K = 8 and σ = ¼. The script `experiments/x2_horizon.py` uses 20 development paths and 60 test paths per point. Its outputs in `results/x2h/` are `x2h_dev.partial.csv`, `x2h_selected.csv` and `x2h_test.partial.csv`. The analysis in `experiments/x2h_analyze.py` writes `results/x2h/x2h_summary.md` and `figures/x2h_horizon.pdf` (Figure S8). The `.partial.csv` files contain the full runs. Their names reflect how the scripts save progress.

**Regret relative to random play.** We divide each method's regret by the expected regret of uniform random play on the same path and average the ratios over the 60 test paths. We use the window selected on development paths for each method. D-UCB has the lowest classical regret on the development paths at every point. The ratio to D-UCB divides mean quantum regret by mean D-UCB regret. Brackets give a 95% paired bootstrap interval.

| T | V_T | quantum surrogate | classical surrogate | SE-restart | SW-UCB | D-UCB | Rexp3 | ratio to D-UCB [95% CI] | c∗ |
|---|---|---|---|---|---|---|---|---|---|
| 10⁶ | 30 | 0.786 | 0.922 | 0.948 | 0.853 | 0.813 | 0.994 | 0.97 [0.96, 0.97] | 1.2 |
| 10⁶ | 250 | 0.931 | 0.927 | 0.968 | 0.854 | 0.814 | 0.993 | 1.14 [1.14, 1.15] | < 1 |
| 10⁷ | 30 | 0.566 | 0.925 | 0.954 | 0.855 | 0.814 | 0.993 | 0.70 [0.69, 0.70] | 2.6 |
| 10⁷ | 250 | 0.745 | 0.923 | 0.944 | 0.854 | 0.811 | 0.994 | 0.92 [0.92, 0.92] | 1.5 |
| 10⁸ | 30 | 0.484 | 0.928 | 0.947 | 0.853 | 0.815 | 0.993 | 0.59 [0.59, 0.59] | 6.6 |
| 10⁸ | 250 | 0.556 | 0.930 | 0.953 | 0.854 | 0.812 | 0.993 | 0.68 [0.68, 0.68] | 2.6 |
| 10⁹ | 30 | 0.329 | 0.924 | 0.951 | 0.852 | 0.813 | 0.993 | 0.40 [0.40, 0.41] | 11.4 |
| 10⁹ | 250 | 0.459 | 0.924 | 0.954 | 0.853 | 0.814 | 0.993 | 0.56 [0.56, 0.56] | 6.8 |

**Horizon slopes.** Regressing log(relative regret) on log T gives slopes of −0.120 [−0.121, −0.120] at V_T = 30 and −0.105 [−0.105, −0.105] at V_T = 250 for the quantum surrogate. The slope of each classical method is within 0.0015 of zero, with bootstrap intervals inside ±0.002.

**Comparison across horizons.** Each tested classical method incurs a nearly constant fraction of the regret of random play. For the quantum surrogate this fraction falls with slopes −0.120 and −0.105, compared with the asymptotic prediction of −1/6. At T = 10⁶, the ratio of quantum to D-UCB regret is already 0.97 at V_T = 30, but is 1.14 at V_T = 250. By T = 10⁷ both ratios are below one. At T = 10⁹ they are 0.40 and 0.56.

**Sensitivity to query cost.** At V_T = 30, c∗ rises from 1.2 to 11.4. At V_T = 250, c∗ starts below 1 at T = 10⁶ and rises from 1.5 at T = 10⁷ to 6.8 at T = 10⁹. The fitted slopes of log c∗ against log T are 0.34 and 0.33. Equating the two regret rates predicts c∗ ∝ (T/V_T)^{1/3}.

At c = 64, near the lower end of the X6 multipliers, the quantum surrogate incurs 0.98 and 0.99 times the regret of random play at T = 10⁹. Extrapolating the T^{1/3} trend would put c∗ in the X6 range of 57–126 at T ≈ 10¹¹–10¹² for V_T = 30 and 6·10¹¹–7·10¹² for V_T = 250. These horizons lie beyond the tested grid. X6 targets 99% confidence for one request, and the surrogate's stricter per-estimate target could require more calls.

## X3: amplitude estimation under drift

The script `experiments/x3_drift_qae.py` uses `qnsb/qae_drift.py` to compute the output distributions exactly. It evolves the phase and reward registers with one oracle per round. A Poisson–binomial recursion gives the distribution of the median of R = 15 votes. The outputs are `results/x3/x3_summary.md`, `results/x3/x3_drift_qae.csv` and `figures/x3_drift_qae.pdf` (Figure S5).

The checks in `tests/test_qae_drift.py` compare the distribution with the textbook law at zero drift, the closed form for the qubit oracle under drift and a separate oracle completion. They also compare the distribution with saved samples from an independent implementation.

Table S4 reports the worst case over six path shapes, 17 centers in [0.3, 0.7] and both oracle completions.

| ε (M) | event | D = 0 | D/ε ≤ 1/4 | D/ε = 1/2 | D/ε = 1 | D/ε = 2 | D/ε = 4 |
|---|---|---|---|---|---|---|---|
| 1/8 (64) | Lemma 2 | 2.7e-8 | ≤ 3.3e-8 | 9.1e-9 | 7.1e-9 | 1.3e-8 | 2.1e-8 |
| 1/8 (64) | start mean | 2.7e-8 | ≤ 1.7e-7 | 1.3e-5 | 1 | 1 | 1 |
| 1/16 (128) | Lemma 2 | 6.1e-9 | ≤ 1.7e-8 | 1.0e-8 | 1.6e-8 | 3.9e-7 | 1.1e-8 |
| 1/16 (128) | start mean | 6.1e-9 | ≤ 4.5e-8 | 1.4e-5 | 1 | 1 | 1 |
| 1/32 (256) | Lemma 2 | 1.1e-8 | ≤ 3.4e-8 | 1.5e-8 | 4.4e-8 | 4.7e-7 | 2.3e-8 |
| 1/32 (256) | start mean | 1.1e-8 | ≤ 8.0e-8 | 1.4e-5 | 1 | 1 | 1 |

The Lemma 2 rows count failures when |μ̂ − μ_t| > ε + D at any round t of the request. The start-mean rows count failures when |μ̂ − μ_start| > ε. The target failure probability is α = 0.01.

**Means outside Proposition 1's family.** Most paths stay inside the band |μ − ½| ≤ σ/2 = ¼ where that family lives. Paths that pair a large drift with an extreme center reach means as low as 0.05 or as high as 0.95. At ε = 1/8 and D = 4ε, only 12 of 204 path–center pairs stay inside the band. Restricting every worst case to paths inside the band leaves the table unchanged, except at D = 4ε for ε = 1/8 (5.2·10⁻¹⁰ instead of 2.1·10⁻⁸) and ε = 1/32 (1.3·10⁻⁸ instead of 2.3·10⁻⁸). The largest Lemma-2 failure is 4.7·10⁻⁷ either way.

**Findings.**
- **Lemma 2.** On the tested grid, failure stays below 5·10⁻⁷ up to D = 4ε. This extends beyond the sufficient condition ε ≥ C₀D. A single vote fails with probability 6–10% in these tests. Taking the median of 15 votes gives the smaller probabilities in the table.
- **Starting mean.** For D ≤ ε/2, the probability that the median differs from the starting mean by more than ε is at most 1.4·10⁻⁵. This is consistent with C₀ = 2 on the tested grid. At D = ε the probability reaches one on the worst path. This illustrates why Lemma 2 allows an extra error D.
- **Average mean.** Accuracy ε relative to the request's average mean also fails, with probability up to 1.4·10⁻² (above α) at D = 2ε and certainly at D = 4ε (`fail_avg` in the summary).
- **Completions.** The canonical (Givens) and qubit (Ry) completions agree to three significant digits in every worst case.
- **Distance from the frozen law.** The total-variation distance between the output law and the law at the frozen average mean grows as the hybrid argument predicts: 0.04–0.05 at D = ε/8 and 0.27–0.34 at D = ε/4. It reaches about 0.95 at D = ε/2. Lemma 2's event keeps holding there, because the output law moves with the mean rather than spreading. The hybrid argument is conservative for this family.

## X4: gate-level amplitude estimation

The script `experiments/x4_gate_noise.py` uses `qnsb/circuit.py` and writes `results/x4/x4_requests.partial.csv` (2,104 requests) and `results/x4/x4_resources.csv`. Running `python experiments/x4_gate_noise.py --analyze` produces `results/x4/x4_summary.md` and `figures/x4_gate_noise.pdf` (Figure S6).

**Validation.** The tests in `tests/test_circuit.py` compare the noiseless gate-level calculation with the exact distribution from X3 to 10⁻¹¹. The reference data in `tests/reference/banditbench-2.1.0.json` allow the tests to check the gate list, depth, CX count and noisy output distributions against an independent implementation. The distributions agree to 10⁻¹⁰.

**Resources per vote (Table S5).** The circuit determines these counts exactly.

| M | qubits | oracle calls | gates | CX | depth |
|---|---|---|---|---|---|
| 8 | 4 | 15 | 277 | 51 | 262 |
| 16 | 5 | 31 | 573 | 108 | 542 |
| 32 | 6 | 63 | 1143 | 212 | 1094 |
| 64 | 7 | 127 | 2265 | 417 | 2190 |
| 128 | 8 | 255 | 4477 | 813 | 4374 |
| 256 | 9 | 511 | 8873 | 1598 | 8734 |
| 512 | 10 | 1023 | 17623 | 3150 | 17446 |
| 1024 | 11 | 2047 | 35085 | 6243 | 34862 |
| 2048 | 12 | 4095 | 69957 | 12407 | 69686 |
| 4096 | 13 | 8191 | 139653 | 24720 | 139326 |

Gates and depth grow linearly in M, at about 17 compiled gates and 3 CX per oracle call.

**Drift and gate noise (Table S6).** Each cell gives the highest probability of exceeding the error bound in Lemma 2 over paths, centers and D/ε ∈ {0, ¼, 1, 2, 4}. We apply depolarizing noise at rate p2 after each CX and p1 = p2/10 after each one-qubit gate.

| ε (M) | p2 = 0 | 3·10⁻⁵ | 10⁻⁴ | 3·10⁻⁴ | 10⁻³ |
|---|---|---|---|---|---|
| 1/8 (64) | 5.5·10⁻⁹ | 7.6·10⁻⁹ | 1.5·10⁻⁸ | 9.7·10⁻⁸ | 8.4·10⁻⁶ |
| 1/16 (128) | 7.0·10⁻⁹ | 1.5·10⁻⁸ | 6.3·10⁻⁸ | 1.2·10⁻⁶ | 1.9·10⁻⁴ |
| 1/32 (256) | 9.6·10⁻⁹ | 2.9·10⁻⁸ | 2.8·10⁻⁷ | 1.3·10⁻⁵ | 2.4·10⁻³ |

- **Voting.** A single vote fails with probability 0.02–0.35. Taking the median of 15 votes brings the failure probability below α = 0.01 in every cell.
- **Drift.** At ε = 1/16 and 1/32, drift up to 4ε raises the failure probability by at most a factor of 2.4 over the stationary request. At D = 4ε it lowers it because the allowed error increases with D.
- **ε = 1/8.** The stationary failure probability is unusually small (3.4·10⁻¹² without noise). Drift raises it by a large factor, but to at most 8.4·10⁻⁶.

**Stationary noise thresholds (Table S7).** Each entry is the largest tested rate at which the failure probability stays at or below α at every center. Successive rates differ by factors of 2 to 3.3. When the highest tested rate passes, as at M = 32, the entry gives only a lower bound on the threshold.

| M | CX per vote | per-gate p2 | p2 × CX | oracle calls per vote | per-oracle p | p × calls |
|---|---|---|---|---|---|---|
| 32 | 212 | 10⁻² | 2.1 | 63 | 10⁻¹ | 6.3 |
| 64 | 417 | 5·10⁻³ | 2.1 | 127 | 3·10⁻² | 3.8 |
| 128 | 813 | 2·10⁻³ | 1.6 | 255 | 10⁻² | 2.6 |
| 256 | 1598 | 10⁻³ | 1.6 | 511 | 3·10⁻³ | 1.5 |

Across the tested grid, the tolerated per-gate rate falls roughly as 1/M, corresponding to about two expected CX errors per vote. At larger M, finer estimates require proportionally lower gate error rates.

## X6: accuracy of one estimation request under drift

The script `experiments/x6_request_accuracy.py` uses `qnsb/request_accuracy.py`. The file `results/x6/x6_requests.partial.csv` contains each evaluated design and starting mean. The summary `results/x6/x6_summary.md` gives all 25 drift rates. Figure 2(c) shows the best error at each rate and Figure S4(b) shows the effect of request length.

**Best request at each drift rate (Table S3).** We measure the 99th percentile of the largest absolute error over the request. For each design we take the worst case across 26 starting means, then select the best design for each method. Length counts oracle calls, one per round.

| v | quantum error | M, R | length | classical error | length | classical / quantum |
|---|---|---|---|---|---|---|
| 10⁻⁹ | 2.47·10⁻⁴ | 2¹⁴, 5 | 163,835 | 1.78·10⁻³ | 1,143,480 | 7.19 |
| 10⁻⁸ | 7.97·10⁻⁴ | 2¹², 5 | 40,955 | 3.83·10⁻³ | 262,144 | 4.80 |
| 10⁻⁷ | 2.60·10⁻³ | 2¹¹, 5 | 20,475 | 8.24·10⁻³ | 55,109 | 3.17 |
| 10⁻⁶ | 7.73·10⁻³ | 2⁹, 5 | 5,115 | 1.78·10⁻² | 11,585 | 2.30 |
| 10⁻⁵ | 2.55·10⁻² | 2⁷, 5 | 1,275 | 3.83·10⁻² | 2,656 | 1.50 |
| 10⁻⁴ | 8.25·10⁻² | 2⁶, 5 | 635 | 8.25·10⁻² | 558 | 1.00 |
| 10⁻³ | 2.40·10⁻¹ | 2⁴, 5 | 155 | 1.77·10⁻¹ | 99 | 0.74 |

Five votes are best at every rate.

**Exponents.** We fit log–log slopes over all 25 rates.

| | quantum | classical |
|---|---|---|
| best error against v | 0.498 (theory ½) | 0.333 (theory ⅓) |
| best length against v | −0.515 (theory −½) | −0.666 (theory −⅔) |

Over v ≤ 10⁻⁶ alone, the error exponents are 0.500 and 0.333. With v = V_T/T, the error exponents are the per-round form of the √(V_T T) and V_T^{1/3} T^{2/3} rates. The quantum length exponent is that of w∗ = √(Q_σ T/V_T).

**Crossover.** The methods are equally accurate near v = 10⁻⁴ per call. At slower drift rates the ratio of sampling error to quantum error grows roughly as v^{−1/6}. It reaches 2.3, 4.8 and 7.2 at v = 10⁻⁶, 10⁻⁸ and 10⁻⁹, respectively. At those rates the best classical requests last 2.3, 6.4 and 7.0 times as long as the best quantum requests. At v = 10⁻³ the quantum error is 1.36 times the classical error (0.2400 versus 0.1768).

**Constants.** For error ε, the best quantum request needs 57–126 times σ/ε calls and the best classical request needs 12–17 times (σ/ε)² calls.
- **Classical.** The factor is close to (1.5 × 2.58)² ≈ 15, the 99% normal quantile inflated by the balance with drift.
- **Quantum.** One vote of canonical amplitude estimation uses 2M − 1 calls and resolves the mean to about one grid step, at most 2πσ/M. Five votes gave the lowest error at 99% confidence at each tested rate.

**Request length.** Figure S4(b) plots error against length at v = 10⁻⁴, 10⁻⁶ and 10⁻⁸. Each curve initially falls as statistical error decreases, then rises when drift dominates. The best designs follow slopes of −1 for amplitude estimation and −½ for sampling as a function of length.

**Relation to the regret experiments.** The budget and arm sweeps cover v = V_T/T from 3·10⁻⁵ to 4·10⁻³, spanning the crossover. The surrogates omit the cost multipliers measured here. At T = 10⁹, X1 and X2H together cover v from 3·10⁻⁸ to 4·10⁻⁶. In this range, the error of sampling is 1.8–3.7 times that of amplitude estimation for a single request.

## Software and hardware

The laptop experiments used a 12-core Apple M4 Pro with 24 GB of memory and macOS 27.2.1. The software was Python 3.12.15, NumPy 2.5.5, Numba 0.68.1, SciPy 1.18.1 and Matplotlib 3.11.2. Figure export used CairoSVG 2.8 with Cairo. Generating the independent reference data used mpmath.

| Laptop experiment | Elapsed time with up to 11 workers |
|---|---|
| X1 main run | 42 min |
| X1 with δ proportional to 1/T | 1.3 min |
| X2 | 6–7 min per family |
| X3 | 21 s |
| X6 | 21 s with 8 workers (2.5 core-minutes) |
| Accounting check | 13 s |

Rerunning the accounting check and X3 reproduced the saved CSVs byte for byte. For X2, X2H and X4 the `seconds` column records wall-clock time. Parallel runs may append rows in different orders. Compare numerical results by the experiment settings and trial identifiers.

The full X2H and X4 runs each used one 64-core node on the Alpine cluster at the University of Colorado Boulder with Python 3.12.16, NumPy 2.5.5, Numba 0.68.1 and SciPy 1.18.1.

| Experiment | Processors | Elapsed time | CPU core-hours |
|---|---|---|---|
| X2H | One 64-core AMD EPYC 7713 | 1 h 44 min (81 min development, 23 min test) | 82.2 |
| X4 | Two 32-core AMD EPYC 7543 | 42.5 min | 44.4 |
