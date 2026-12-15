#!/bin/bash -l
# X2 horizon sweep: T = 1e6..1e9 on the switching-leader family, every method
# tuned (about 27 core-hours; roughly 1-1.5 h on 64 cores).  Resumable: if the
# job hits its time limit, submit it again and finished jobs are skipped.
#   sbatch alpine/x2_horizon.sbatch
#SBATCH --job-name=qnsb-x2h
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --account=ucb-general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --time=08:00:00
#SBATCH --output=qnsb-x2h-%j.out
source "${QNSB_ROOT:-/projects/$USER/q_nonstationary_bandits}/alpine/common.sh"

python experiments/x2_horizon.py --workers "$SLURM_CPUS_PER_TASK"
echo "x2h done: results in $QNSB_RESULTS/x2h"
