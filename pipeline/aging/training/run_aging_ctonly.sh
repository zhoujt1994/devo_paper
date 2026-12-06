#!/bin/bash
# Step 1 of methods/5_02_aging_training_rollout_pairing_rule.md: train one aging model.
# Recipe: latent Devo (autoencoder, K = 100), hidden size 1024, weight decay 0.05, dropout 0.3, 40,000 steps, EMA 0.9999,
# expression-noise augmentation 0.3, cell-type label only (DEVO_LU_LABEL=celltype; the brain region is never given), target label
# = source label, microenvironment = mean expression of the 48 nearest cells added to the target token (DEVO_FM_NBR_MEAN=1).
# `nosp` arms zero the microenvironment embedding (DEVO_FM_NON_SPATIAL=True).
# Usage : bash run_aging_ctonly.sh {sp|nosp}_{fwd|rand|ot50} GPU
# Input : $DEVO_PAPER_WORK/aging/datasets/aging_h5ct_<pairing>/ (step 5 of methods/5_01_*.md)
# Output: $DEVO_PAPER_WORK/aging/aging_h5ct_latent_<arm>/{model.pt, model_0.9999.pt, ckpt_*.pt}; logs/train_aging_h5ct_<arm>.log
# Resources: 1 GPU, 10 loader workers; memory and run time were not recorded.
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); source "$HERE/../../env.sh"
: "${DEVO_PKG:?set DEVO_PKG to the checkout of the Devo package (branch spatial_release)}"
PY=${PY:-python}; W=$DEVO_PAPER_WORK/aging; mkdir -p "$W/logs"; cd "$W"
MODE=${1%%_*}; KIND=${1#*_}; P=${CT_PREFIX:-aging_h5ct}
export DEVO_LU_ROOT=$W/datasets/${P}_$KIND DEVO_LU_NBR_FILE=nbr_idx48.npy DEVO_LU_LABEL=celltype
export DEVO_LATENT=ae DEVO_LATENT_K=100 DEVO_LATENT_REC=1.0 DEVO_LATENT_BASIS=$DEVO_LU_ROOT/latent_basis_train.npz
export DEVO_LU_TGT_CT=src DEVO_FM_HIDDEN=1024 DEVO_FM_WD=0.05 DEVO_FM_DROPOUT=0.3 DEVO_FM_ANNEAL_STEPS=40000
export DEVO_FM_NBR_MEAN=1 DEVO_LU_AUG_NOISE=0.3
export DEVO_KEEP_CKPT=2500 DEVO_FM_SAVE_INTERVAL=2500 NUMPY_MADVISE_HUGEPAGE=0 CUDA_VISIBLE_DEVICES=$2
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 DEVO_NUM_WORKERS=10
[ "$MODE" = nosp ] && export DEVO_FM_NON_SPATIAL=True
RUN=${P}_latent_$1; mkdir -p "$W/$RUN"
export DEVO_FM_LOGGER_DIR=$W/$RUN
$PY $HERE/38_train_lung_npy.py > logs/train_${P}_$1.log 2>&1 && echo "DONE $1"
