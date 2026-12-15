#!/usr/bin/env bash
# Shared job environment for the Alpine batch scripts (sourced, not run).
#   QNSB_ROOT        the repository checkout (default: /projects/$USER/q_nonstationary_bandits)
#   QNSB_RESULTS     where results go (default: /scratch/alpine/$USER/qnsb_results;
#                    CURC asks compute jobs to write to /scratch/alpine)
#   QNSB_ENV         the conda environment made by setup_env.sh, as a path
#                    (default: /projects/$USER/software/anaconda/envs/qnsb)
#   NUMBA_CACHE_DIR  compiled-code cache (default: /scratch/alpine/$USER/numba_cache)
set -euo pipefail
: "${QNSB_ROOT:=/projects/$USER/q_nonstationary_bandits}"
: "${QNSB_RESULTS:=/scratch/alpine/$USER/qnsb_results}"
: "${QNSB_ENV:=/projects/$USER/software/anaconda/envs/qnsb}"
: "${NUMBA_CACHE_DIR:=/scratch/alpine/$USER/numba_cache}"
export QNSB_ROOT QNSB_RESULTS NUMBA_CACHE_DIR
mkdir -p "$QNSB_RESULTS" "$NUMBA_CACHE_DIR"

# module and conda scripts read unset variables: relax -u around them
set +u
module purge
module load miniforge
# a batch shell may not have conda's shell function yet
declare -F conda >/dev/null || eval "$(conda shell.bash hook)"
conda activate "$QNSB_ENV"
set -u

# one process per core: keep every library single-threaded
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONUNBUFFERED=1

cd "$QNSB_ROOT"
# nproc honours OMP_NUM_THREADS, set to 1 above: count without it
echo "host $(hostname), $(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc) cores visible, ${SLURM_CPUS_PER_TASK:-?} allocated"
python -c "import sys, numpy, numba; print('python', sys.version.split()[0], '| numpy', numpy.__version__, '| numba', numba.__version__)"
echo "results -> $QNSB_RESULTS"
