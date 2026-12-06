#!/bin/bash
# Steps 1 to 5 of methods/5_01_aging_atlas_registration_pairs.md: build the training and evaluation stores of the mouse brain aging atlas.
# Input : $DEVO_PAPER_DATA/aging/aging_coronal.h5ad  (MERFISH atlas, Zenodo 13883177: 20 mice, one coronal section each,
#         3.4 to 34.5 months, 300 genes); $DEVO_PKG/datasets (label names)
# Output: $DEVO_PAPER_WORK/aging/datasets/{aging_moscot_npy, aging_rawxy_ctreg, aging_h5_fwd, aging_h5ct_fwd, aging_h5ct_rand,
#         aging_h5ct_ot50}
# Usage : bash aging_1_data.sh [GPU]      PY = python of the Devo environment, PYM = python of the moscot environment
# Resources: 1 GPU for steps 2 and 5 of methods/5_01_*.md; memory and run time were not recorded.
set -eu
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); source "$HERE/../../env.sh"
: "${DEVO_PKG:?set DEVO_PKG to the checkout of the Devo package (branch spatial_release)}"
PY=${PY:-python}; PYM=${PYM:-python}; GPU=${1:-0}; DS=$DEVO_PAPER_WORK/aging/datasets
export NUMPY_MADVISE_HUGEPAGE=0; mkdir -p "$DS"
$PY $HERE/120_aging_store_prep.py                                            # step 1 of methods/5_01_*.md -> $DS/aging_moscot_npy
DEVO_MOSCOT_GPU=$GPU DEVO_MOSCOT_MAXN=8000 DEVO_MOSCOT_ROUNDS=11 \
  $PYM $HERE/121_aging_moscot_pairs.py                                       # step 2 of methods/5_01_*.md: list of consecutive transitions for step 3 of methods/5_01_*.md
$PY $HERE/126_aging_latent_basis.py                                          # step 1 of methods/5_01_*.md: z-score basis (first held-out list)
OPENBLAS_NUM_THREADS=16 $PY $HERE/133_aging_rawxy_store.py                   # step 3 of methods/5_01_*.md: registration within cell type
OPENBLAS_NUM_THREADS=8 DEVO_AG_HELD=7,57,46,80,86 DEVO_AG_TAG=aging_h5_fwd \
  $PY $HERE/140_aging_split_store.py                                         # step 4 of methods/5_01_*.md: held-out mice 7, 57, 46, 80, 86; basis refitted
# step 5 of methods/5_01_*.md: training pairs matched on the cell type only. fwd = nearest registered cell, rand = random, ot50 = balanced
# entropic optimal transport (length scale 50 um; the pairing of the paper). fwd is also the root of inference and scoring.
DEVO_CT_SRC=$DS/aging_h5_fwd DEVO_CT_PREFIX=aging_h5ct CUDA_VISIBLE_DEVICES=$GPU \
  $PY $HERE/143_aging_ctonly_stores.py fwd rand ot50                         # -> $DS/aging_h5ct_{fwd,rand,ot50}
for t in fwd rand ot50; do [ -s "$DS/aging_h5ct_$t/train_pairs.parquet" ] || { echo "missing store aging_h5ct_$t"; exit 1; }; done
echo "aging data DONE"
