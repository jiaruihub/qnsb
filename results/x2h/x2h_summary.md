# X2, horizon sweep: tuned methods on the switching-leader family

Mean test regret relative to uniform random play on the same paths (1 = no learning), every method at the window selected on 20 development paths.  Ratio = quantum surrogate (c = 1) / best classical method (chosen on the development paths among the classical surrogate and the four methods on actual rewards), with a 95% paired bootstrap interval.  c* = estimation-cost multiplier at which the tuned quantum surrogate matches that method.

| T | V_T | K | paths | quantum surrogate | classical surrogate | SE-restart | SW-UCB | D-UCB | Rexp3 | best classical | ratio [95% CI] | c* |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1e+06 | 30 | 8 | 60 | 0.786 | 0.922 | 0.948 | 0.853 | 0.813 | 0.994 | D-UCB | 0.97 [0.96, 0.97] | 1.2 |
| 1e+06 | 250 | 8 | 60 | 0.931 | 0.927 | 0.968 | 0.854 | 0.814 | 0.993 | D-UCB | 1.14 [1.14, 1.15] | <1 |
| 1e+07 | 30 | 8 | 60 | 0.566 | 0.925 | 0.954 | 0.855 | 0.814 | 0.993 | D-UCB | 0.70 [0.69, 0.70] | 2.6 |
| 1e+07 | 250 | 8 | 60 | 0.745 | 0.923 | 0.944 | 0.854 | 0.811 | 0.994 | D-UCB | 0.92 [0.92, 0.92] | 1.5 |
| 1e+08 | 30 | 8 | 60 | 0.484 | 0.928 | 0.947 | 0.853 | 0.815 | 0.993 | D-UCB | 0.59 [0.59, 0.59] | 6.6 |
| 1e+08 | 250 | 8 | 60 | 0.556 | 0.930 | 0.953 | 0.854 | 0.812 | 0.993 | D-UCB | 0.68 [0.68, 0.68] | 2.6 |
| 1e+09 | 30 | 8 | 60 | 0.329 | 0.924 | 0.951 | 0.852 | 0.813 | 0.993 | D-UCB | 0.40 [0.40, 0.41] | 11.4 |
| 1e+09 | 250 | 8 | 60 | 0.459 | 0.924 | 0.954 | 0.853 | 0.814 | 0.993 | D-UCB | 0.56 [0.56, 0.56] | 6.8 |

## Horizon slopes

Slope of log(regret / uniform play) against log T (0: a constant fraction of random play; the rates predict 0 for every classical method on this family and a negative slope, -1/6 asymptotically, for the quantum learner).

| V_T | K | quantum surrogate | classical surrogate | SE-restart | SW-UCB | D-UCB | Rexp3 |
|---|---|---|---|---|---|---|---|
| 30 | 8 | -0.120 [-0.121, -0.120] | +0.001 [+0.000, +0.001] | +0.000 [-0.000, +0.000] | -0.000 [-0.001, +0.000] | +0.000 [-0.000, +0.000] | -0.000 [-0.000, -0.000] |
| 250 | 8 | -0.105 [-0.105, -0.105] | -0.000 [-0.000, -0.000] | -0.001 [-0.002, -0.001] | -0.000 [-0.000, -0.000] | +0.000 [-0.000, +0.000] | +0.000 [-0.000, +0.000] |
