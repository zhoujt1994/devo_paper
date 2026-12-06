#!/bin/bash
# Step 5 of methods/4a_06_morphogen_heldout_dose.md: STATE on one unseen-dose case (training and inference).
#
# Recipe (the same as training/run_state_morph1980_v3.sh): keops and geomloss check, data build, `state tx train`
# (cell_set_len 256, batch 32, 4 workers, 8,000 steps, train_seed = SEED), final.ckpt, inference with
# inference/state_morphogen_infer.py (STATE_USE_LATENT=1). STATE_KEEP_ALL_CKPTS=1 writes a checkpoint every 1,000
# steps; after a preemption the newest one is copied to last.ckpt and training resumes from it.
# The dose feature of a factor is log10(1 + dose) / log10(1 + largest training dose), so an unseen dose is a new
# point on a continuous axis (above 1 when the held-out level is the largest dose of the factor). The copy of a
# step checkpoint to last.ckpt goes through a temporary file, and a step checkpoint that does not load is skipped.
#
# Inputs:  $MORPH_DOSE/data/<tag>/train_random.zarr and test.zarr (step 2 of methods/4a_06_morphogen_heldout_dose.md).
# Outputs: $MORPH_DOSE/state/<tag>_s<SEED>/pred/morphogen_test_{generated,true,ctrl}_adata.h5ad
# Environment: CASE=<FACTOR>:<level>, SEED (the paper uses 42), STEPS (8000), STATE_ENV_BIN, CUDA_PATH.
# Resources used: 1 GPU, 16 CPUs, 64 GB; about 3 h per run.
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../lib/paths.sh"
CV=$MORPH_DOSE
CASE=${CASE:?}
F=${CASE%%:*}; L=${CASE##*:}
SP=${STATE_ENV_BIN:?set STATE_ENV_BIN to the bin folder of the python environment that holds STATE}
STATE_PREFLIGHT=${STATE_PREFLIGHT:-$MORPH_PIPE/lib/keops_geomloss_preflight.py}
SEED=${SEED:-42}
TAG=$($SP/python -c "print('${F}'.lower()+f'{float(\"${L}\"):g}')")
O=$CV/state/${TAG}_s${SEED}
mkdir -p $O/data
export STATE_TRAIN_Z=$CV/data/${TAG}/train_random.zarr
export STATE_TEST_Z=$CV/data/${TAG}/test.zarr
[ -d $STATE_TRAIN_Z ] && [ -d $STATE_TEST_Z ] || { echo "missing zarrs" >&2; exit 1; }
export STATE_OUT=$O
export PYTHONDONTWRITEBYTECODE=1
export PATH=$SP:$PATH
export PYTHONUNBUFFERED=1
export CUDA_PATH=${CUDA_PATH:-/usr/local/cuda-12.6}
export LD_LIBRARY_PATH=$CUDA_PATH/lib64:$CUDA_PATH/targets/x86_64-linux/lib:$(ls -d $SP/../lib/python3.12/site-packages/nvidia/*/lib 2>/dev/null | tr '\n' ':')$LD_LIBRARY_PATH
export LIBRARY_PATH=$CUDA_PATH/lib64:$CUDA_PATH/lib64/stubs:$CUDA_PATH/targets/x86_64-linux/lib
export CPATH=$CUDA_PATH/targets/x86_64-linux/include:$CUDA_PATH/include
mkdir -p "$CV/state"; cd "$CV/state"
echo "=== case $CASE ($TAG) seed $SEED host=$(hostname) ($(date)) ==="
echo "=== PREFLIGHT $(date +%T) ==="
$SP/python $STATE_PREFLIGHT 2>&1 | tee $O/preflight.log
grep -q PREFLIGHT_OK $O/preflight.log || { echo "PREFLIGHT FAILED"; exit 1; }

if [ ! -f "$O/data/.built" ]; then
  echo "=== BUILD DATA $(date +%T) ==="
  rm -f $O/data/.built
  $SP/python "$MORPH_PIPE/data_prep/make_state_morphogen1980_v3.py"
  touch $O/data/.built
fi

STEPS=${STEPS:-8000}
CKDIR=$O/run/morphogen/checkpoints
# Resume: STATE_KEEP_ALL_CKPTS=1 makes the installed state/tx/utils/__init__.py:158-167
# write step{N}.ckpt every val_freq=1000 steps. On a requeue the newest one is copied to
# last.ckpt, which _train.py:289-294 resumes from. Checkpointing only; the training recipe is
# unchanged. Older step checkpoints are deleted so at most one (plus last) is on disk.
export STATE_KEEP_ALL_CKPTS=1
if [ ! -f "$CKDIR/final.ckpt" ]; then
  _new=""
  for _c in $(ls -1 "$CKDIR"/step*.ckpt 2>/dev/null | sort -r); do
    if $SP/python -c "import torch,sys; torch.load(sys.argv[1],map_location='cpu',weights_only=False)" "$_c" 2>/dev/null; then
      _new=$_c; break
    else echo "=== UNLOADABLE $_c, skipping ==="; rm -f "$_c"; fi
  done
  if [ -n "$_new" ]; then
    cp "$_new" "$CKDIR/last.ckpt.tmp" && mv "$CKDIR/last.ckpt.tmp" "$CKDIR/last.ckpt"; echo "=== RESUME from $_new ==="
    ls -1 "$CKDIR"/step*.ckpt | sort | head -n -1 | xargs -r rm -f
  else
    rm -f "$CKDIR/last.ckpt"
  fi
  echo "=== TRAIN steps=$STEPS seed=$SEED out=$O $(date +%T) ==="
  $SP/state tx train data.kwargs.toml_config_path=$O/config.toml data.kwargs.embed_key=X_hvg \
    data.kwargs.pert_col=perturbation data.kwargs.batch_col=batch data.kwargs.cell_type_key=cell_type \
    data.kwargs.control_pert=control data.kwargs.perturbation_features_file=$O/pert_features.pt \
    data.kwargs.num_workers=4 data.kwargs.barcode=false model.kwargs.cell_set_len=256 \
    training.max_steps=$STEPS training.batch_size=32 training.val_freq=1000 \
    training.train_seed=$SEED \
    training.ckpt_every_n_steps=1000 \
    use_wandb=false model=state output_dir=$O/run name=morphogen 2>&1 | grep -vaE "it/s\]$"
fi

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
echo "=== BEST CKPT: $CK ==="
ls -la "$CKDIR" 2>/dev/null
rm -f "$CKDIR"/step*.ckpt   # only final.ckpt is scored
[ -z "$CK" ] && { echo "NO CKPT"; exit 1; }
# the global step actually reached (must equal STEPS)
$SP/python -c "import torch,sys; c=torch.load(sys.argv[1],map_location='cpu',weights_only=False); print('CKPT_GLOBAL_STEP', c.get('global_step'))" "$CK"

PRED=$O/pred
if [ ! -f "$PRED/morphogen_test_ctrl_adata.h5ad" ]; then
  echo "=== ALIGNED INFER $(date +%T) ==="
  STATE_MD=$O/run/morphogen STATE_CKPT="$CK" STATE_USE_LATENT=1 STATE_PRED_DIR=$PRED \
    $SP/python "$MORPH_PIPE/inference/state_morphogen_infer.py"
fi
n=$(ls "$PRED"/morphogen_test_{generated,true,ctrl}_adata.h5ad 2>/dev/null | wc -l)
[ "$n" = 3 ] || { echo "ERROR: expected 3 adatas in $PRED, found $n" >&2; exit 1; }
echo "=== STATE_CASE_DONE case=$CASE seed=$SEED $(date +%T) ==="
