#!/usr/bin/env bash
# Reproduce the main parameter study and retained diagnostics for
#   "Non-Stationary Quantum Bandits under a Variation Budget"
#
# Usage:
#   bash run_all.sh          # full run  (~3-5 min on a laptop)
#   bash run_all.sh --fast   # fewer trials/points for a quick look (~20 s)
set -e
cd "$(dirname "$0")"
FAST="${1:-}"

echo "== E1 + E3  ->  figures/figure1_e1_e3  (regret vs T; exponent vs beta) =="
python3 run_e1_e3.py $FAST

echo "== E2       ->  figures/figure2_e2     (coherence-window U-shapes) =="
python3 run_e2.py $FAST

echo "== E5       ->  figures/figure3_e5     (parameter-free wrapper) =="
python3 run_e5.py $FAST

echo "== E4 + E6  ->  figures/figure4_e4, figure5_e6  (supplementary) =="
python3 run_e4_e6.py $FAST

echo "== S1--S3   ->  figures/figure6_scaling_sweeps (budget, arms, restart window) =="
python3 run_scaling_sweeps.py $FAST

echo
echo "Done. Main-study and diagnostic figures are in figures/; raw data are in results/."
