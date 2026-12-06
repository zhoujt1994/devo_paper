#!/bin/bash
# Launcher of the `otrajlin` baseline (Linear sc on Tasks 3 and 4): step 5 of methods/2_08_baselines_linear.md.
#   1. data_prep/ot_trace_seed_late.py     three couplings E9.5..E12.5 with the seed cells forced in   (moscot / JAX)
#   2. inference/ot_trace_build_linear.py  ancestors by backward argmax, per-cell line, value at E13.5
# The two steps run in two environments: set OT_PY to the python that has moscot (default: python) and
# BL_PY to the python of the scoring environment (default: python).
# It must be run again whenever the seed of Tasks 3 and 4 changes, because the forced subsample changes.
# Resources requested by the original job: 16 CPUs, 256 GB, 12 h limit, CPU only (elapsed time of the original
# run: about 2 h, from the time stamps of its outputs; the job record is no longer available).
#   bash run_otrajlin_t34.sh         or         sbatch --cpus-per-task=16 --mem=256G --time=12:00:00 run_otrajlin_t34.sh
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../lib/paths.sh"
"${OT_PY:-python}" "$BL_HOME/data_prep/ot_trace_seed_late.py"
"${BL_PY:-python}" "$BL_HOME/inference/ot_trace_build_linear.py"
echo OTRAJLIN_T34_DONE
