#!/bin/bash
# Step 5 of methods/6_01_lung_dataset_pairs_training_prediction.md: train one lung model with pipeline/aging/training/38_train_lung_npy.py.
# Recipe: latent Devo (autoencoder, K = 100), hidden size HIDDEN, weight decay WD. The cell-type label of the target is replaced
# by the null label with probability P (DEVO_LU_TGT_CT=mix); when DEVO_LU_TGT_CT_P_START and _END are set (lung_2_train.sh: 0 and
# 1), that probability rises linearly over the schedule and P is not used. `spatial` adds the mean of the 6 nearest spots of the
# source to the target token (DEVO_FM_NBR_MEAN=1); `nospatial` zeroes that embedding (DEVO_FM_NON_SPATIAL=True).
# Usage : bash run_latent_fix.sh NAME {spatial|nospatial} P HIDDEN WD GPU
# Input : $DEVO_PAPER_WORK/lung/datasets/lung_moscot_npy/ (step 4 of methods/6_01_*.md)
# Output: $DEVO_PAPER_WORK/lung/lung15_latent_<NAME>_{nbrmean|nosp}/{model.pt, ckpt_005000.pt, ckpt_010000.pt, ...}
# Resources: 1 GPU, 10 loader workers; memory and run time were not recorded.
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); source "$HERE/../../env.sh"
: "${DEVO_PKG:?set DEVO_PKG to the checkout of the Devo package (branch spatial_release)}"
PY=${PY:-python}; W=$DEVO_PAPER_WORK/lung; mkdir -p "$W/logs"; cd "$W"
export DEVO_LU_ROOT=$W/datasets/lung_moscot_npy
export DEVO_LATENT=ae DEVO_LATENT_K=100 DEVO_LATENT_REC=1.0 DEVO_LATENT_BASIS=$DEVO_LU_ROOT/latent_basis_train.npz
export DEVO_LU_TGT_CT=mix DEVO_LU_TGT_CT_P=$3 DEVO_FM_HIDDEN=$4 DEVO_FM_WD=$5
export DEVO_KEEP_CKPT=10000 DEVO_FM_SAVE_INTERVAL=5000 NUMPY_MADVISE_HUGEPAGE=0 CUDA_VISIBLE_DEVICES=$6
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 DEVO_NUM_WORKERS=10
case $2 in
  spatial)   export DEVO_FM_NBR_MEAN=1; RUN=lung15_latent_$1_nbrmean ;;
  nospatial) export DEVO_FM_NON_SPATIAL=True; RUN=lung15_latent_$1_nosp ;;
esac
mkdir -p "$W/$RUN"
export DEVO_FM_LOGGER_DIR=$W/$RUN
$PY $HERE/../../aging/training/38_train_lung_npy.py > logs/train_latent_fix_$1_$2.log 2>&1
