#!/bin/bash
# Step 5 of methods/4a_02_morphogen_heldout_combinations.md: STATE on the deployed split of the morphogen screen (training and inference).
#
# What it does: checks keops and geomloss, builds the STATE training data from the deployed zarrs
# (data_prep/make_state_morphogen1980_v3.py), trains with `state tx train` (cell_set_len 256, batch 32, 4 workers,
# 8,000 steps), takes the checkpoint with the lowest validation loss in its file name or else final.ckpt, and
# predicts with inference/state_morphogen_infer.py (STATE_USE_LATENT=1; `state tx infer` is not used because it
# returns its input when the input has no control cells). A preempted job restarts from step 0.
#
# Inputs:  the deployed train and test zarr (step 6 of methods/4a_01_morphogen_panels_design_and_split.md).
# Outputs: $MORPH_R2/state_morph1980_v3[_s<SEED>]/ (data, run, checkpoints);
#          $MORPH_R2/results_state_morph1980_v3[_s<SEED>]/step000000/morphogen_test_{generated,true,ctrl}_adata.h5ad
# Environment: SEED (42, 7, 13), STEPS (8000), STATE_ENV_BIN, CUDA_PATH.
# Resources used: 1 GPU, 16 CPUs, 64 GB; about 3 h.
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../lib/paths.sh"
REPO=$MORPH_R2
mkdir -p "$REPO"; cd "$REPO"
SP=${STATE_ENV_BIN:?set STATE_ENV_BIN to the bin folder of the python environment that holds STATE}
STATE_PREFLIGHT=${STATE_PREFLIGHT:-$MORPH_PIPE/lib/keops_geomloss_preflight.py}
# SEED=<n> gives a run its own data, checkpoint and prediction folders. `training.train_seed` is the option that
# reaches pl.seed_everything of STATE; `seed` under [model] is another field and is not used by this model.
SEED=${SEED:-42}
SUF=""
if [ "$SEED" != "42" ]; then SUF="_s${SEED}"; fi
O=$REPO/state_morph1980_v3${SUF}
export STATE_TRAIN_Z=$MORPH_DS/devo_pretraining_sets/morphogen_train_sets2_panel1980_v3.zarr
export STATE_TEST_Z=$MORPH_DS/devo_testsets/morphogen_test_sets2_panel1980_v3.zarr
export STATE_OUT=$O
# The data build is identical across seeds, so a replicate reuses seed 42's dev.h5ad
# and pert_features.pt rather than rebuilding them. Only config.toml has to be rewritten,
# because it carries the absolute path of the data directory.
if [ "$SEED" != "42" ] && [ ! -f "$O/data/dev.h5ad" ]; then
  mkdir -p "$O/data"
  _base=$REPO/state_morph1980_v3
  for f in data/dev.h5ad pert_features.pt; do
    if [ ! -f "$_base/$f" ]; then echo "ERROR: $_base/$f missing" >&2; exit 1; fi
    ln -sf "$_base/$f" "$O/$f"
  done
  printf '[datasets]\ndev = "%s/data"\n\n[training]\ndev = "train"\n\n[zeroshot]\n\n[fewshot]\n' "$O" > "$O/config.toml"
  echo "seeded $O from $_base (data symlinked, config rewritten)"
fi
export PATH=$SP:$PATH
export PYTHONUNBUFFERED=1
export CUDA_PATH=${CUDA_PATH:-/usr/local/cuda-12.6}
export LD_LIBRARY_PATH=$CUDA_PATH/lib64:$CUDA_PATH/targets/x86_64-linux/lib:$(ls -d $SP/../lib/python3.12/site-packages/nvidia/*/lib 2>/dev/null | tr '\n' ':')$LD_LIBRARY_PATH
export LIBRARY_PATH=$CUDA_PATH/lib64:$CUDA_PATH/lib64/stubs:$CUDA_PATH/targets/x86_64-linux/lib
export CPATH=$CUDA_PATH/targets/x86_64-linux/include:$CUDA_PATH/include

echo "=== PREFLIGHT $(date +%T) ==="
$SP/python $STATE_PREFLIGHT 2>&1 | tee "$O.preflight.log"
grep -q PREFLIGHT_OK "$O.preflight.log" || { echo "PREFLIGHT FAILED"; exit 1; }

if [ ! -f "$O/data/dev.h5ad" ] || [ "${REBUILD:-0}" = "1" ]; then
  echo "=== BUILD DATA $(date +%T) ==="
  $SP/python "$MORPH_PIPE/data_prep/make_state_morphogen1980_v3.py"
fi

STEPS=${STEPS:-8000}
echo "=== TRAIN steps=$STEPS seed=$SEED out=$O $(date +%T) ==="
$SP/state tx train data.kwargs.toml_config_path=$O/config.toml data.kwargs.embed_key=X_hvg \
  data.kwargs.pert_col=perturbation data.kwargs.batch_col=batch data.kwargs.cell_type_key=cell_type \
  data.kwargs.control_pert=control data.kwargs.perturbation_features_file=$O/pert_features.pt \
  data.kwargs.num_workers=4 data.kwargs.barcode=false model.kwargs.cell_set_len=256 \
  training.max_steps=$STEPS training.batch_size=32 training.val_freq=1000 \
  training.train_seed=$SEED \
  training.ckpt_every_n_steps=1000 \
  use_wandb=false model=state output_dir=$O/run name=morphogen 2>&1 | grep -vaE "it/s\]$"

CKDIR=$O/run/morphogen/checkpoints
CK=$($SP/python - "$CKDIR" <<'PY'
import sys, glob, os, re
d = sys.argv[1]
cks = [c for c in glob.glob(d + "/*.ckpt") if os.path.basename(c) != "last.ckpt"]
def vl(c):
    m = re.search(r"val[_-]?loss=([0-9.]+)", os.path.basename(c))
    return float(m.group(1)) if m else float("inf")
best = min(cks, key=vl) if cks else ""
if not best or vl(best) == float("inf"):
    f = d + "/final.ckpt"
    best = f if os.path.exists(f) else (cks[0] if cks else "")
print(best)
PY
)
echo "=== BEST CKPT: $CK ==="; ls -la "$CKDIR" 2>/dev/null
[ -z "$CK" ] && { echo "NO CKPT"; exit 1; }

echo "=== ALIGNED INFER $(date +%T) ==="
STATE_MD=$O/run/morphogen STATE_CKPT="$CK" STATE_USE_LATENT=1 \
  STATE_PRED_DIR=$REPO/results_state_morph1980_v3${SUF}/step000000 \
  $SP/python "$MORPH_PIPE/inference/state_morphogen_infer.py"
echo "=== done $(date +%T) ==="
