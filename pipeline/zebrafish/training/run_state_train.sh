#!/bin/bash
#SBATCH --job-name=zst
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=6:00:00
#SBATCH --requeue
# Step 4 of methods/4b_02_zebrafish_training_and_predictions.md. STATE on one zebrafish training (TRN).
# resources used: 1 GPU, 8 CPU, 40 GB (maximum resident memory 16 to 30 GB); 33 min for 28,000 steps (H4S2).
#
# The call is the one used for STATE on the embryo data, with three changes: basal_mapping_strategy is read from
# state/<TRN>/strategy.txt (batch = plate-matched controls for the S1 trainings, random otherwise), batch_encoder=false (the
# batch is the hash plate; an encoder would add a plate channel), and a checkpoint every CKEVERY steps (all kept:
# STATE_KEEP_ALL_CKPTS=1). After a preemption, last.ckpt is set to the newest step checkpoint and training resumes.
# STATE_MMAP, STATE_KEEP_ALL_CKPTS and STATE_BATCHED_FETCH are switches of the patched STATE / cell-load installation that the
# baselines part of the pipeline describes; prebuild_obsm_mmap.py belongs to that part too (set PREBUILD_OBSM_MMAP to its path).
#
# Environment: TRN (H1S1 | H2S1 | H2strictS1 | H1S2 | H3S3 | H4S3 | H4S2), STSEED (42, 1, 2; default 42),
#              STSTEPS (default 28000, the value of every run of the paper), CKEVERY (4000), STBATCH (16), STNW (8 workers).
#              STATE_BIN = folder with the `state` and `python` executables of the STATE environment (default: from PATH).
# Inputs:  $DEVO_PAPER_WORK/zebrafish/state/<TRN>/{data/dev.h5ad, data/pert_features.pt, data/config.toml, strategy.txt} (step 3 of methods/4b_02_zebrafish_training_and_predictions.md)
# Outputs: $DEVO_PAPER_WORK/zebrafish/state/<TRN>/run_s<STSEED>/run/checkpoints/{step*.ckpt, final.ckpt}
# Usage:   TRN=H4S2 STSEED=42 bash pipeline/zebrafish/training/run_state_train.sh
set -eo pipefail
: "${TRN:?set TRN}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
B=$DEVO_PAPER_WORK/zebrafish
[ -n "${STATE_BIN:-}" ] && export PATH=$STATE_BIN:$PATH
export PYTHONUNBUFFERED=1
PREBUILD=${PREBUILD_OBSM_MMAP:-$DEVO_PAPER_REPO/pipeline/baselines/data_prep/prebuild_obsm_mmap.py}
export STATE_MMAP=1 STATE_KEEP_ALL_CKPTS=1 STATE_BATCHED_FETCH=${STATE_BATCHED_FETCH:-1}
echo "loader: STATE_MMAP=$STATE_MMAP STATE_BATCHED_FETCH=${STATE_BATCHED_FETCH:-0} num_workers=${STNW:-8}"
D=$B/state/$TRN; ARM=$D/run_s${STSEED:-42}; STEPS=${STSTEPS:-28000}; CK=${CKEVERY:-4000}; STRAT=$(cat "$D/strategy.txt")
python -c "import torch,sys; d=torch.load(sys.argv[1], weights_only=True); print('preflight pert_features', len(d))" "$D/data/pert_features.pt"
( cd "$(dirname "$PREBUILD")" && python "$PREBUILD" "$D/data/dev.h5ad" X_hvg )      # memory-mapped copy of obsm X_hvg next to the h5ad
mkdir -p "$ARM"; CKDIR=$ARM/run/checkpoints
_N=$(ls -t "$CKDIR"/step*.ckpt 2>/dev/null | head -1 || true)
if [ -n "$_N" ] && { [ ! -f "$CKDIR/last.ckpt" ] || [ "$_N" -nt "$CKDIR/last.ckpt" ]; }; then cp "$_N" "$CKDIR/last.ckpt.tmp" && mv "$CKDIR/last.ckpt.tmp" "$CKDIR/last.ckpt"; echo "resume from $_N"; fi
echo "=== STATE $TRN steps=$STEPS strategy=$STRAT $(hostname) $(date) ==="
state tx train training.train_seed=${STSEED:-42} \
  data.kwargs.toml_config_path=$D/data/config.toml data.kwargs.embed_key=X_hvg \
  data.kwargs.output_space=gene data.kwargs.pert_rep=onehot data.kwargs.basal_rep=sample \
  data.kwargs.num_workers=${STNW:-8} data.kwargs.batch_col=batch data.kwargs.pert_col=perturbation \
  data.kwargs.cell_type_key=cell_type data.kwargs.control_pert=control \
  data.kwargs.basal_mapping_strategy=$STRAT data.kwargs.should_yield_control_cells=true \
  data.kwargs.map_controls=true data.kwargs.n_basal_samples=1 \
  data.kwargs.barcode=false data.kwargs.pin_memory=true data.kwargs.store_raw_basal=false data.kwargs.int_counts=false \
  data.kwargs.perturbation_features_file=$D/data/pert_features.pt \
  training.max_steps=$STEPS training.batch_size=${STBATCH:-16} training.val_freq=$CK training.ckpt_every_n_steps=$CK \
  model.kwargs.batch_encoder=false use_wandb=false model=state output_dir=$ARM name=run 2>&1 | grep -vaE "it/s\]$"
echo "STATE_TRAIN_DONE $TRN"
