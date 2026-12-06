#!/bin/bash
# Step 5 of methods/2_10_baselines_state.md: train one STATE arm (the single STATE training launcher).
# What it does: builds the memory-map sidecars (prebuild_obsm_mmap.py) and calls `state tx train`.
#
#   STATE_DATA=<name>  REQUIRED. A build under <state_data>/: <name>/data/{dev.h5ad,pert_features.pt,config.toml}.
#                      The [datasets] path of the config must point INTO that folder.
#   STATE_ARM=<name>   REQUIRED. The run is written to work/baselines/checkpoints/<name>/run.
#   STSEED=<n>         training.train_seed, default 42.
#   STEK=X_hvg|X_se    embed_key. X_hvg = STATE-expr, X_se = STATE-embed (ST+SE). Default X_hvg.
#   STSTEPS=<n>        training.max_steps, default 48000.
#   STATE_STEP_BALANCE=1   read by the patched cell-load sampler: each species supplies 1/3 of the training steps.
#
# The six benchmark arms (step 5 of methods/2_10_baselines_state.md):
#   STATE-expr   STATE_DATA=state_expr_nc_tgt STATE_STEP_BALANCE=1 STEK=X_hvg
#                (STATE_ARM, STSEED) = (state_expr_nc_tgt_bal, 42), (state_expr_nc_tgt_bal_s1, 1), (state_expr_nc_tgt_bal_s2, 2)
#   STATE-embed  STATE_DATA=state_se_nc_tgt STEK=X_se               (STATE_STEP_BALANCE not set)
#                (STATE_ARM, STSEED) = (state_se_nc_tgt, 42), (state_se_nc_tgt_s1, 1), (state_se_nc_tgt_s2, 2)
#
# Resources of the original runs: 1 GPU, 96 GB requested, 23 h 59 min limit, requeue allowed.
#   STATE-expr (species-balanced): 24 CPUs allocated, elapsed 1 h 45 min to 2 h 02 min, peak memory 21 to 37 GB.
#   STATE-embed: about 2 h per run, peak memory 61 to 65 GB.
#
# Inputs:  <state_data>/<STATE_DATA>/data/ (step 3)
# Outputs: work/baselines/checkpoints/<STATE_ARM>/run/ : config.yaml, pert_onehot_map.pt, batch_onehot_map.torch,
#          checkpoints/step0004800.ckpt ... step0048000.ckpt, last.ckpt, final.ckpt (final.ckpt is the one used)
# Software: arc-state 0.11.2 with configs/state_local_patch.diff (STATE_KEEP_ALL_CKPTS) and cell-load 0.10.4 with
#           configs/cell_load_local_patch.diff (STATE_MMAP, STATE_STEP_BALANCE). Without the two patches the
#           variables below are ignored silently.
#
# ONE DELIBERATE DEVIATION FROM STOCK STATE: batch_encoder=true. It is an nn.Embedding over the
# `batch` column, which in these builds holds the SPECIES, so without it the model gets no species
# signal at all -- not viable for a cross-species benchmark. Everything else is STATE's shipped
# default and is NOT overridden here.
#
# cell_set_len / batch_size: STOCK (512 / 16). `max_position_embeddings` interpolates from cell_set_len in
# STATE's own config, so it must NOT be pinned separately.
#
# MEMORY: use STATE_MMAP (below), NOT STATE_INMEM. INMEM caches the obsm matrix per worker. Measured on the
# 2,216,471-row build: h5 11.7 GB @2.11 batch/s, inmem 274.3 GB @10.57, mmap 76.3 GB @7.81.
set -e
set -o pipefail                              # else the trainer's status is masked by the grep below
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../data_prep/state_env.sh"
export STATE_MMAP=1
export STATE_KEEP_ALL_CKPTS=1                # stock callback is save_top_k=1; keep every iterate

DATA="$SD/${STATE_DATA:?set STATE_DATA=<build name under the state_data folder>}"
ARM="$BL_CKPT/${STATE_ARM:?set STATE_ARM=<arm name>}"
SEED=${STSEED:-42}
EK=${STEK:-X_hvg}
STEPS=${STSTEPS:-48000}
[ -f "$DATA/data/config.toml" ]      || { echo "FATAL: no $DATA/data/config.toml"; exit 1; }
[ -f "$DATA/data/pert_features.pt" ] || { echo "FATAL: no $DATA/data/pert_features.pt"; exit 1; }
grep -q "$DATA/data" "$DATA/data/config.toml" || {
  echo "FATAL: $DATA/data/config.toml does not point at its own folder (stale path?)"; exit 1; }
# cell_load calls torch.load with the weights_only=True default, which refuses numpy scalar types.
# A features dict built from np.unique has np.str_ keys and dies AFTER the job has a GPU.
$ST_PY -c "
import torch, sys
try:
    d = torch.load(sys.argv[1], weights_only=True)
except Exception as e:
    sys.exit(f'FATAL: pert_features.pt is not loadable under weights_only=True ({e.__class__.__name__}). '
             'Keys must be plain str.')
print(f'  preflight: pert_features.pt OK ({len(d)} entries)')
" "$DATA/data/pert_features.pt"
mkdir -p "$ARM"

# STATE_MMAP needs its sidecars. Build them HERE, in ONE process: lazily they are built inside
# whichever of the workers touches the key first and all of them race. expr aliases input and target
# to the same X_hvg cache; se needs X_se (input) AND X_hvg (the hardcoded gene-space target).
KEYS=$( [ "$EK" = X_hvg ] && echo "X_hvg" || echo "X_se X_hvg" )
$ST_PY "$HERE/../data_prep/prebuild_obsm_mmap.py" "$DATA/data/dev.h5ad" $KEYS

# RESUME AFTER PREEMPTION. `state tx train` resumes from <ckpt dir>/last.ckpt and needs no
# flag -- but Lightning only writes last.ckpt when a run FINISHES, so a killed run leaves nothing
# to resume from, restarts at step 0, and writes step0004800-v1.ckpt beside the old one.
#
# The periodic step*.ckpt ARE full training states (global_step, optimizer_states, loops),
# so seeding last.ckpt from the newest one is all that is missing. Copy, do not
# symlink: Lightning rewrites last.ckpt at the end, and a symlink risks writing through to the
# step file it points at.
# STALE last.ckpt IS THE TRAP. The copy seeded here stays frozen at the step it was made from while
# training moves on. Seeding only when last.ckpt is ABSENT therefore makes every later requeue resume
# from that same frozen step. Re-seed whenever a step checkpoint is NEWER than last.ckpt.
CKDIR="$ARM/run/checkpoints"
# `|| true`: on a FRESH run CKDIR does not exist, ls fails, and under set -e + pipefail this assignment
# would end the job silently before training.
_NEWEST=$(ls -t "$CKDIR"/step*.ckpt 2>/dev/null | head -1 || true)
if [ -d "$CKDIR" ] && [ -n "$_NEWEST" ] && \
   { [ ! -f "$CKDIR/last.ckpt" ] || [ "$_NEWEST" -nt "$CKDIR/last.ckpt" ]; }; then
  # newest by mtime = the surviving attempt
  echo "=== RESUMING: seeding last.ckpt from $(basename $_NEWEST)"
  cp "$_NEWEST" "$CKDIR/last.ckpt.tmp" && mv "$CKDIR/last.ckpt.tmp" "$CKDIR/last.ckpt"
fi

echo "=== STATE train | data=$DATA arm=$ARM embed_key=$EK seed=$SEED steps=$STEPS ==="
$ST_CLI tx train training.train_seed=$SEED \
  data.kwargs.toml_config_path=$DATA/data/config.toml data.kwargs.embed_key=$EK \
  data.kwargs.output_space=gene data.kwargs.pert_rep=onehot data.kwargs.basal_rep=sample \
  data.kwargs.num_workers=8 data.kwargs.batch_col=batch data.kwargs.pert_col=perturbation \
  data.kwargs.cell_type_key=cell_type data.kwargs.control_pert=control \
  data.kwargs.basal_mapping_strategy=random data.kwargs.should_yield_control_cells=true \
  data.kwargs.map_controls=true data.kwargs.n_basal_samples=1 \
  data.kwargs.barcode=false data.kwargs.pin_memory=true data.kwargs.store_raw_basal=false \
  data.kwargs.int_counts=false \
  data.kwargs.perturbation_features_file=$DATA/data/pert_features.pt \
  training.max_steps=$STEPS training.batch_size=${STBATCH:-16} training.val_freq=4800 \
  training.ckpt_every_n_steps=4800 \
  model.kwargs.batch_encoder=true \
  use_wandb=false model=state output_dir=$ARM name=run 2>&1 | grep -vaE "it/s\]$"
echo "STATE_TRAIN_DONE data=$DATA arm=$ARM seed=$SEED"
