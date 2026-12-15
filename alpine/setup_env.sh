#!/usr/bin/env bash
# One-time setup on Alpine.  Run it on a compile node, not the login node:
#
#   acompile                     # interactive compile session (up to 4 cores)
#   bash /projects/$USER/q_nonstationary_bandits/alpine/setup_env.sh
#
# Creates the conda environment at a path under /projects/$USER, with the
# package cache there too, as CURC recommends (the home directory is small).
# ~/.condarc is not changed.  Nothing is installed from the repository: the
# scripts import qnsb from the checkout.
set -euo pipefail
: "${QNSB_ROOT:=/projects/$USER/q_nonstationary_bandits}"
: "${QNSB_ENV:=/projects/$USER/software/anaconda/envs/qnsb}"
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-/projects/$USER/.conda_pkgs}"

set +u
module purge
module load miniforge
declare -F conda >/dev/null || eval "$(conda shell.bash hook)"
if [ ! -d "$QNSB_ENV/conda-meta" ]; then
    conda create -y -p "$QNSB_ENV" -c conda-forge python=3.12 numpy numba scipy matplotlib \
        pytest mpmath
fi
conda activate "$QNSB_ENV"
set -u

cd "$QNSB_ROOT"
python -c "import numpy, numba, scipy; print('numpy', numpy.__version__, 'numba', numba.__version__, 'scipy', scipy.__version__)"
# Test the circuit simulator and amplitude-estimation laws with bundled fixtures.
python -m pytest -q tests/test_circuit.py tests/test_qae_drift.py
echo "environment ready: $QNSB_ENV"
