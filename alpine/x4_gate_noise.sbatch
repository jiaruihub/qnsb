#!/bin/bash -l
# X4 gate-level amplitude estimation under drift and depolarizing noise
# (about 15 core-hours; roughly 30-45 min on 64 cores).  Resumable.
#   sbatch alpine/x4_gate_noise.sbatch
#SBATCH --job-name=qnsb-x4
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --account=ucb-general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --time=04:00:00
#SBATCH --output=qnsb-x4-%j.out
source "${QNSB_ROOT:-/projects/$USER/q_nonstationary_bandits}/alpine/common.sh"

python experiments/x4_gate_noise.py --workers "$SLURM_CPUS_PER_TASK"
echo "x4 done: results in $QNSB_RESULTS/x4"
