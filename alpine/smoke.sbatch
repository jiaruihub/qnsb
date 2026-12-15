#!/bin/bash -l
# Five-minute check of both experiments on the testing QoS (results go to
# $QNSB_RESULTS/x2h_smoke and x4_smoke).  Submit from the repository root:
#   sbatch alpine/smoke.sbatch
#SBATCH --job-name=qnsb-smoke
#SBATCH --partition=acpu
#SBATCH --qos=cpu-testing
#SBATCH --account=ucb-general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:30:00
#SBATCH --output=qnsb-smoke-%j.out
source "${QNSB_ROOT:-/projects/$USER/q_nonstationary_bandits}/alpine/common.sh"

# the checks X2H and X4 rely on: a failure stops the job
python -m pytest -q tests/test_circuit.py tests/test_qae_drift.py
# Figure 2's bit-for-bit reproduction was verified on macOS (Apple silicon).  On
# another platform the last digits of a few totals may differ; that does not
# affect X2H or X4, so a failure here is reported and the job goes on.
python -m pytest -q tests/test_reproduce_fig2.py \
    || echo "NOTE: Figure 2 did not reproduce bit for bit on this platform (not used by X2H or X4)"
python experiments/x2_horizon.py --smoke --workers "$SLURM_CPUS_PER_TASK"
python experiments/x4_gate_noise.py --smoke --workers "$SLURM_CPUS_PER_TASK"
echo "smoke done"
