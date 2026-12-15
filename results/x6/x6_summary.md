# X6: accuracy of one estimation request under drift

Two-point rewards, sigma = 0.5; error = 99% quantile of max_t |mu_hat - mu_t| over the request, worst case over the starting means. Lengths are oracle calls (rounds). Both sides tuned per drift rate.

| v | quantum error | M | R | length | classical error | length | classical / quantum |
|---|---|---|---|---|---|---|---|
| 1.00e-09 | 2.472e-04 | 2^14 | 5 | 163,835 | 1.776e-03 | 1,143,480 | 7.19 |
| 1.78e-09 | 3.547e-04 | 2^14 | 5 | 163,835 | 2.151e-03 | 808,563 | 6.07 |
| 3.16e-09 | 4.303e-04 | 2^13 | 5 | 81,915 | 2.607e-03 | 571,740 | 6.06 |
| 5.62e-09 | 6.140e-04 | 2^13 | 5 | 81,915 | 3.158e-03 | 370,728 | 5.14 |
| 1.00e-08 | 7.966e-04 | 2^12 | 5 | 40,955 | 3.826e-03 | 262,144 | 4.80 |
| 1.78e-08 | 1.084e-03 | 2^12 | 5 | 40,955 | 4.634e-03 | 169,979 | 4.27 |
| 3.16e-08 | 1.534e-03 | 2^12 | 5 | 40,955 | 5.616e-03 | 120,194 | 3.66 |
| 5.62e-08 | 1.841e-03 | 2^11 | 5 | 20,475 | 6.805e-03 | 84,990 | 3.70 |
| 1.00e-07 | 2.600e-03 | 2^11 | 5 | 20,475 | 8.242e-03 | 55,109 | 3.17 |
| 1.78e-07 | 3.289e-03 | 2^10 | 5 | 10,235 | 9.991e-03 | 35,734 | 3.04 |
| 3.16e-07 | 4.663e-03 | 2^10 | 5 | 10,235 | 1.211e-02 | 25,268 | 2.60 |
| 5.62e-07 | 6.136e-03 | 2^9 | 5 | 5,115 | 1.467e-02 | 17,867 | 2.39 |
| 1.00e-06 | 7.729e-03 | 2^9 | 5 | 5,115 | 1.778e-02 | 11,585 | 2.30 |
| 1.78e-06 | 1.136e-02 | 2^9 | 5 | 5,115 | 2.154e-02 | 8,192 | 1.90 |
| 3.16e-06 | 1.356e-02 | 2^8 | 5 | 2,555 | 2.609e-02 | 5,312 | 1.92 |
| 5.62e-06 | 1.890e-02 | 2^8 | 5 | 2,555 | 3.158e-02 | 3,756 | 1.67 |
| 1.00e-05 | 2.547e-02 | 2^7 | 5 | 1,275 | 3.830e-02 | 2,656 | 1.50 |
| 1.78e-05 | 3.400e-02 | 2^7 | 5 | 1,275 | 4.635e-02 | 1,722 | 1.36 |
| 3.16e-05 | 4.519e-02 | 2^6 | 5 | 635 | 5.619e-02 | 1,218 | 1.24 |
| 5.62e-05 | 5.486e-02 | 2^6 | 5 | 635 | 6.826e-02 | 861 | 1.24 |
| 1.00e-04 | 8.245e-02 | 2^6 | 5 | 635 | 8.247e-02 | 558 | 1.00 |
| 1.78e-04 | 1.034e-01 | 2^5 | 5 | 315 | 9.972e-02 | 362 | 0.96 |
| 3.16e-04 | 1.468e-01 | 2^5 | 5 | 315 | 1.210e-01 | 279 | 0.82 |
| 5.62e-04 | 1.913e-01 | 2^4 | 5 | 155 | 1.458e-01 | 197 | 0.76 |
| 1.00e-03 | 2.400e-01 | 2^4 | 5 | 155 | 1.768e-01 | 99 | 0.74 |

**Slopes** (log-log least squares over every drift rate):

- best error against v: quantum 0.498 (theory 1/2), classical 0.333 (theory 1/3);
- best length against v: quantum -0.515 (theory -1/2), classical -0.666 (theory -2/3).
- over v <= 1e-6 only: quantum error slope 0.500, classical 0.333.

**Crossover.** The two sides are equally accurate at v = 1.00e-04; quantum requests are more accurate below it.
The classical/quantum error ratio runs from 7.19 (slowest drift) to 0.74 (fastest).

**Length of the best request relative to the cost model** (Figure 2 prices accuracy eps at sigma/eps quantum and (sigma/eps)^2 classical calls):

- quantum: L* = (57.4 to 125.6) x sigma/eps*;
- classical: n* = (12.4 to 16.8) x (sigma/eps*)^2.
