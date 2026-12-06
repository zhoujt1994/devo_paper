#!/bin/bash
# Step 1 of methods/2_10_baselines_state.md: build the two STATE training h5ads from the training zarrs.
# What it does: calls make_state_xsp.py twice with the settings of the benchmark arms.
#   BUILD=at   adjacent stage pairs   (427,517 rows; 249,215 unique cells; it is embedded with SE-600M in step 2)
#   BUILD=rp   every ordered pair j>i (2,216,471 rows; mouse 78, zebrafish 45, human 3 pairs; the training data)
#   BUILD=both (default)
# Inputs:  work/embryo/zarr/devo_<species>_ot_alltime_data.zarr, work/embryo/datasets/mouse_data/
# Outputs: <state_data>/state_xsp_at/ and <state_data>/state_xsp_rp/ (data/dev.h5ad, pert_features.pt, config.toml, infer/)
# Resources: CPU only. The rp build takes 12 min and 49 GB of process memory.
# BASE_SHARED_U and BASE_SRC_COND only change pert_features.pt,
# which step 3 replaces; they are left at their defaults (0) here.
set -e -o pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/state_env.sh"
BUILD="${BUILD:-both}"
if [ "$BUILD" = at ] || [ "$BUILD" = both ]; then
  STATE_ALLTIME=1 STATE_OUT="$SD/state_xsp_at" $ST_PY "$HERE/make_state_xsp.py"
fi
if [ "$BUILD" = rp ] || [ "$BUILD" = both ]; then
  STATE_ALLTIME=1 STATE_RANDOM_PAIRS=1 STATE_OUT="$SD/state_xsp_rp" $ST_PY "$HERE/make_state_xsp.py"
fi
echo "STATE_XSP_DONE $BUILD"
