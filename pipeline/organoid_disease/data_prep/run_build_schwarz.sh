#!/bin/bash
# Launcher of data_prep/build_schwarz.py (step 4 of methods/3_06_asd_mouse_cortex_data.md).
# The two optimal-transport solves need moscot and JAX on a GPU (DEVO_OT_PY = python of that environment).
# Output check: schwarz_time.zarr and cells.npz are newer than the start of the job.
# Resources used: 1 GPU, 8 CPUs, 16 GB (128 GB requested), 10 minutes.
#SBATCH --job-name=schw_build
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=3:00:00
#SBATCH --requeue
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"
G="$DEVO_PAPER_REPO/pipeline/organoid_disease"; H="$DEVO_PAPER_WORK/organoid_disease/schwarz2026"; PY=${DEVO_PY:-python}
PY=${DEVO_OT_PY:-$PY}
export PYTHONPATH="${DEVO_PKG:?set DEVO_PKG to the checkout of the Devo package}:$PYTHONPATH" JAX_PLATFORMS=cuda
$PY -c "import jax; d=jax.devices(); print('JAX devices:', d); assert d[0].platform=='gpu', d"
mkdir -p "$H/build"; MARK=$(mktemp -p "$H/build" .mark.XXXX)
$PY -u "$G/data_prep/build_schwarz.py"
[ "$H/zarr/schwarz_time.zarr/zarr.json" -nt "$MARK" ] && [ "$H/build/cells.npz" -nt "$MARK" ] || { echo "STALE OR MISSING OUTPUT"; exit 1; }
rm -f "$MARK"; echo "SCHW_BUILD_DONE $(date)"
