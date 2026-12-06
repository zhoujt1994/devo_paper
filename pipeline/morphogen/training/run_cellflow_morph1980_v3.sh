#!/bin/bash
# Step 6 of methods/4a_02_morphogen_heldout_combinations.md: CellFlow on the deployed split of the morphogen screen.
#
# What it does: sets the library path that JAX needs to see the GPU (the nvjitlink library of the CellFlow
# environment is not on the loader path; without it JAX runs on CPU without an error), asserts that JAX sees a GPU,
# and calls training/cellflow_morphogen1980_v3.py. Training and inference are two calls: first without CF_INFER,
# then with CF_INFER=1. A seed other than the default is run with CF_SEED=<s>,
# CF_OUT_DIR=$MORPH_R2/cellflow_morph1980_v3_ckpt_s<s> and CF_PRED_DIR=$MORPH_R2/results_cellflow_morph1980_v3_s<s>/step000000.
#
# Inputs:  the deployed train and test zarr (step 6 of methods/4a_01_morphogen_panels_design_and_split.md).
# Outputs: $MORPH_R2/cellflow_morph1980_v3_ckpt*/ and $MORPH_R2/results_cellflow_morph1980_v3*/step000000/.
# Environment: ITERS (50000), CHUNK (5000), CF_BATCH (1024), CF_INFER, CF_SEED, CF_OUT_DIR, CF_PRED_DIR, CELLFLOW_ENV.
# Resources used: 1 GPU, 14 CPUs, 128 GB; 13 min for training.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../lib/paths.sh"
REPO=$MORPH_R2
mkdir -p "$REPO"; cd "$REPO"
CP=${CELLFLOW_ENV:?set CELLFLOW_ENV to the root of the CellFlow environment}
SP=$CP/lib/python3.12/site-packages/nvidia
export LD_LIBRARY_PATH=$SP/nvjitlink/lib:$SP/cusparse/lib:$SP/cublas/lib:$SP/cudnn/lib:$SP/cufft/lib:$SP/cusolver/lib:$SP/curand/lib:$SP/nccl/lib:$SP/cuda_runtime/lib:${LD_LIBRARY_PATH:-}
ITERS=${ITERS:-50000}; CHUNK=${CHUNK:-5000}
echo "=== CellFlow morphogen v3  iters=$ITERS batch=${CF_BATCH:-1024} infer=${CF_INFER:-0} host=$(hostname) ($(date)) ==="
$CP/bin/python - <<'PY'
import jax, sys
d = jax.devices()
print("JAX devices:", d, flush=True)
if not any(x.platform in ("gpu", "cuda") for x in d):
    sys.exit("FAIL: JAX sees no GPU. The LD_LIBRARY_PATH block did not take, and a CPU "
             "run takes about 51 hours instead of minutes. Fix the path, do not wait.")
print("GPU OK", flush=True)
PY
$CP/bin/python "$MORPH_PIPE/training/cellflow_morphogen1980_v3.py" "$ITERS" "$CHUNK"
echo "=== done ($(date)) ==="
