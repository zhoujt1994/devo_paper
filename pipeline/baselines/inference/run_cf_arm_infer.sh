#!/bin/bash
# Step 3 of methods/2_09_baselines_cellflow.md: one-step inference of ONE CellFlow model on the six mouse test pairs.
# What it does: names the checkpoint, the output tag and the conditioning, then calls cellflow_mouse_zarr_infer.py.
# The predictions are row-aligned to the 2,500 source cells of each evaluation zarr, which every method is scored on.
#   CF_ARMDIR    work/baselines/checkpoints/<run>     CF_SPACE    gene|pca|vae
#   CF_PREFIX_   checkpoint prefix                    CF_OUT_TAG  tag of the prediction files
#   CF_CKPT_DIR  folder of the checkpoint (default <CF_ARMDIR>/checkpoint; the sweep checkpoints are in .../checkpoint/sweep)
#   CF_BASIS, CF_VAEPARAMS   latent projection for pca / vae (set by run_cf_benchmark_infer.sh)
#   BASE_SHARED_U, BASE_SRC_COND   conditioning of the model, as in training
# Inputs:  the checkpoint (step 1); work/embryo/scores/ref/test_zarrs/<src>_<tgt>_unknown.zarr
# Outputs: work/baselines/predictions/cellflow/pred_<CF_OUT_TAG>_<tgt>_unknown.npy (6 files)
# Resources of the original runs: 1 GPU, 8 CPUs, 64 GB requested; 19 s to 5 min per model.
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/paths.sh"
_CFENV="$(dirname "$(dirname "$(command -v "$CELLFLOW_PY")")")"
export LD_LIBRARY_PATH=$(ls -d "$_CFENV"/lib/python3.*/site-packages/nvidia/*/lib 2>/dev/null | tr '\n' ':')${LD_LIBRARY_PATH:-}
# The checkpoint at a fixed iteration is used, never the *_BEST file (that file is selected on scored test pairs).
export CF_CKPT_DIR="${CF_CKPT_DIR:-$CF_ARMDIR/checkpoint}"
export CF_PRED_PREFIX="$CF_PREFIX_"
export CF_OUT_TAG="$CF_OUT_TAG"
export CF_BALANCED=1
# The conditioning must be the one that the model was trained with; the caller supplies it.
export BASE_SHARED_U=${BASE_SHARED_U:-0} BASE_SRC_COND=${BASE_SRC_COND:-0}
"$CELLFLOW_PY" "$HERE/cellflow_mouse_zarr_infer.py" "${CF_SPACE:-gene}"
echo "CF_ARM_INFER_DONE $CF_OUT_TAG"
