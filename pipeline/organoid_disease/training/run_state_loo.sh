#!/bin/bash
# Step 3 of methods/3_03_organoid_benchmark_comparison_methods.md: STATE from random initialization on the training studies of one fold of the organoid
# five-fold benchmark, then one-step and rollout inference on every held-out study of the fold.
#
#   1. build the training data of the fold once (data_prep/make_state_loo.py, step 3 of methods/3_03_organoid_benchmark_comparison_methods.md) and its memory-mapped copy
#   2. `state tx train`, 48,000 steps, checkpoint every 4,800 steps (a preempted job resumes from last.ckpt)
#   3. inference with the checkpoints at 24,000 and 48,000 steps (inference/run_bl_loo_infer.sh, step 5 of methods/3_03_organoid_benchmark_comparison_methods.md);
#      the paper uses the checkpoint at 24,000 steps (tags f5stscratch24000_s<seed>)
# Configuration as the STATE model of the embryo benchmark: X_hvg input, output_space=gene, cell_set_len 512,
# batch_size 16, batch_encoder=true, 1-dimensional target-u perturbation feature.
#
# Inputs   HELD=fold<1-5>, SEED (42, 1, 2 in the paper)
#          within-study OT builds and the embryo STATE data folder (see data_prep/make_state_loo.py)
#          the Copy files of the fold studies (step 2 of methods/3_03_organoid_benchmark_comparison_methods.md), read by the inference scripts
# Outputs  $DEVO_PAPER_WORK/organoid_disease/fold/state/state_data_scratch_<HELD>/data/
#          $DEVO_PAPER_WORK/organoid_disease/fold/state/state_loo_scratch_<HELD>_s<SEED>/run/checkpoints/step00{24000,48000}.ckpt
#          $DEVO_PAPER_WORK/organoid_disease/fold/preds/pred_f5stscratch{24000,48000}_s<SEED>_{1s,ro}_<study>_*.npy
# Resources used: 1 GPU, 10 CPUs, 32 GB peak memory (120 GB requested), 1 h 30 min per fold and seed.
# The STATE environment must be on PATH or STATE_BIN must point to its bin/ folder; set LD_LIBRARY_PATH for the
# CUDA libraries of your system if `state` does not find them.
#
#   HELD=fold1 SEED=42 bash training/run_state_loo.sh
set -e; set -o pipefail
HELD=${HELD:?set HELD=fold<1-5>}; SEED=${SEED:?set SEED}
[[ "$HELD" =~ ^fold([1-5])$ ]] || { echo "HELD must be fold<1-5>, got $HELD"; exit 1; }
K=${BASH_REMATCH[1]}
source "$(dirname "${BASH_SOURCE[0]}")/../../baselines/lib/paths.sh"      # sources pipeline/env.sh; defines BL_HOME, STATE_BIN, CELLFLOW_PY
G="$DEVO_PAPER_REPO/pipeline/organoid_disease"; W="$DEVO_PAPER_WORK/organoid_disease/fold/state"; mkdir -p "$W/logs"
PY=${DEVO_PY:-python}                                                     # python of the Devo environment (data build)
SP=${STATE_BIN:+$STATE_BIN/}                                              # prefix of `state` and of the STATE python
STATE_PREBUILD=${STATE_PREBUILD:-$BL_HOME/data_prep/prebuild_obsm_mmap.py}  # script of the baselines group
export LOO_FOLD=$K DEVO_BL_PREFIX=f5_ PYTHONUNBUFFERED=1
STUDIES_RUN=$($PY -c "import sys; sys.path.insert(0, '$G/modules'); import organoid_common as OC; print(' '.join(OC.ORGANOID_FOLDS[$LOO_FOLD]))" | tail -1)
[ -n "$STUDIES_RUN" ] || { echo "NO FOLD STUDIES"; exit 1; }
export STATE_MMAP=1 STATE_KEEP_ALL_CKPTS=1 STATE_STEP_BALANCE=0
D=$W/state_data_scratch_${HELD}; ARM=$W/state_loo_scratch_${HELD}_s${SEED}
if [ ! -s $D/data/pert_features.pt ]; then      # one build per fold; the lock keeps the three seeds from building at once
  ( flock 9; [ -s $D/data/pert_features.pt ] || LOO_OUT=$D $PY -u "$G/data_prep/make_state_loo.py" ) 9>$W/logs/.lock_stloo_scratch_${HELD}
fi
[ -s $D/data/dev.h5ad ] && [ -s $D/data/pert_features.pt ] || { echo "NO BUILD $D"; exit 1; }
( flock 9; ${SP}python "$STATE_PREBUILD" $D/data/dev.h5ad X_hvg ) 9>$W/logs/.lock_stloo_scratch_${HELD}
STEPS=48000; EVERY=4800; STAMPS="${SC_STAMPS:-24000 48000}"      # scored checkpoints, multiples of 4800
mkdir -p $ARM
echo "=== STATE LOO | held=$HELD seed=$SEED mode=scratch steps=$STEPS init=none ==="
${SP}state tx train training.train_seed=$SEED data.kwargs.toml_config_path=$D/data/config.toml data.kwargs.embed_key=X_hvg \
  data.kwargs.output_space=gene data.kwargs.pert_rep=onehot data.kwargs.basal_rep=sample data.kwargs.num_workers=8 data.kwargs.batch_col=batch \
  data.kwargs.pert_col=perturbation data.kwargs.cell_type_key=cell_type data.kwargs.control_pert=control data.kwargs.basal_mapping_strategy=random \
  data.kwargs.should_yield_control_cells=true data.kwargs.map_controls=true data.kwargs.n_basal_samples=1 data.kwargs.barcode=false \
  data.kwargs.pin_memory=true data.kwargs.store_raw_basal=false data.kwargs.int_counts=false \
  data.kwargs.perturbation_features_file=$D/data/pert_features.pt training.max_steps=$STEPS training.batch_size=16 training.val_freq=$EVERY \
  training.ckpt_every_n_steps=$EVERY model.kwargs.batch_encoder=true model.kwargs.cell_set_len=512 \
  use_wandb=false model=state output_dir=$ARM name=run 2>&1 | grep -vaE "it/s\]$"
for IT in $STAMPS; do
  CK=$ARM/run/checkpoints/step$(printf '%07d' $IT).ckpt; [ -f "$CK" ] || { echo "NO CHECKPOINT $CK"; ls $ARM/run/checkpoints; exit 1; }
  for M in ${MODES:-onestep rollout}; do LOO_MODE=$M METHOD=state TAG=f5stscratch${IT}_s${SEED} MD=$ARM/run CKPT=$CK PF=$D/data/pert_features.pt STUDIES="$STUDIES_RUN" bash "$G/inference/run_bl_loo_infer.sh"; done
done
echo "STATE_LOO_DONE held=$HELD seed=$SEED mode=scratch"
