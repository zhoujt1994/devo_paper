#!/bin/bash
# Step 6 of methods/6_01_lung_dataset_pairs_training_prediction.md and steps 1 and 2 of
# methods/6_02_lung_change_accuracy_composition_states.md: predict the LUAD spots of the held-out patients from their precursor sections
# (target cell-type label withheld), then the two benchmark scripts (ridge regression and the k = 15 cell-type classifier are
# built inside them).
# Usage : bash lung_3_infer.sh [GPU_SPATIAL] [GPU_NOSPATIAL]
# Input : $DEVO_PAPER_WORK/lung/datasets/lung_moscot_npy/, $DEVO_PAPER_WORK/lung/lung15_latent_dyn_{nbrmean,nosp}_c10k/model.pt
# Output: $DEVO_PAPER_WORK/lung/results/lung_visium_s100_dyn10k_{nbrmean,nospat}/preds_dump.npz,
#         results/lung_protocol_benchmark/dyn10k/*.csv
# Resources: 2 GPU (one per model); memory and run time were not recorded.
set -eu
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); source "$HERE/../../env.sh"
: "${DEVO_PKG:?set DEVO_PKG to the checkout of the Devo package (branch spatial_release)}"
PY=${PY:-python}; W=$DEVO_PAPER_WORK/lung; S=$HERE/../scoring; mkdir -p "$W/logs"; cd "$W"
G1=${1:-0}; G2=${2:-1}; R=$W/datasets/lung_moscot_npy
source "$HERE/../../aging/configs/eval_sampler.env"          # Heun, 10 steps, bf16
export NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=8 DEVO_LATENT=ae DEVO_LATENT_K=100 DEVO_LATENT_REC=1.0 DEVO_LATENT_BASIS=$R/latent_basis_train.npz DEVO_FM_HIDDEN=1024
ev () { local out=results/lung_visium_s100_$1; mkdir -p $out
  env DEVO_LU_ROOT=$R DEVO_LU_TESTSPLIT=test DEVO_LU_GPU=$GPU DEVO_LU_OUTDIR=$out DEVO_LU_RUNS=$2 DEVO_LU_TGT_CT=unknown "${@:3}" \
    $PY $HERE/39_deg_eval_lung15.py > logs/eval_s100_$1.log 2>&1; }
GPU=$G1 ev dyn10k_nbrmean lung15_latent_dyn_nbrmean_c10k DEVO_FM_NBR_MEAN=1 DEVO_LU_FORCE_NONSPATIAL=0 &
GPU=$G2 ev dyn10k_nospat  lung15_latent_dyn_nosp_c10k    DEVO_LU_FORCE_NONSPATIAL=1 &
wait
for d in dyn10k_nbrmean dyn10k_nospat; do [ -s results/lung_visium_s100_$d/preds_dump.npz ] || { echo "no prediction dump for $d"; exit 1; }; done
export DEVO_PROT_MODELS="Dyn 10k spatial=dyn10k_nbrmean:DEVO_lung15_latent_dyn_nbrmean_c10k,Dyn 10k no-spatial=dyn10k_nospat:DEVO_lung15_latent_dyn_nosp_c10k"
export DEVO_PROT_OUT=results/lung_protocol_benchmark/dyn10k
$PY $S/130_protocol_benchmark.py     # step 1 of methods/6_02_*.md: population and per-cell-type change correlation (Figure 6B, C)
$PY $S/131_celltype_f1_and_comp.py   # step 2 of methods/6_02_*.md: cell-type F1 (read by step 3 of methods/6_02_*.md)
echo "lung inference DONE"
