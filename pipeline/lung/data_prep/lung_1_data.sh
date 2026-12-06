#!/bin/bash
# Steps 1 to 4 of methods/6_01_lung_dataset_pairs_training_prediction.md: build the paired store of the lung adenocarcinoma progression data.
# Input : $DEVO_PAPER_DATA/lung/{lung_progress.h5ad, lung_visium_tacco.h5ad}: Visium CytAssist sections of AAH, AIS and MIA
#         precursor lesions and LUADs of 25 patients (GEO GSE307534), with cell types from TACCO deconvolution. The preprocessing
#         that made these two files from the GEO archive is not in this repository (methods/6_00_data_and_software.md).
# Output: $DEVO_PAPER_WORK/lung/datasets/{lung_npy, lung_moscot, lung_moscot_npy}
# Usage : bash lung_1_data.sh      PY = python of the Devo environment, PYM = python of the moscot environment (JAX, GPU)
# Resources: 1 GPU for step 3 of methods/6_01_*.md; memory and run time were not recorded.
set -eu
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); source "$HERE/../../env.sh"
PY=${PY:-python}; PYM=${PYM:-python}; DS=$DEVO_PAPER_WORK/lung/datasets
export NUMPY_MADVISE_HUGEPAGE=0; mkdir -p "$DS"
$PY  $HERE/37_preprocess_lung_npy.py          # step 1 of methods/6_01_*.md: base store $DS/lung_npy (X, xy, neighbour table, meta)
$PYM $HERE/40_moscot_lung_prep.py             # step 2 of methods/6_01_*.md: moscot AnnData $DS/lung_moscot/lung_moscot.h5ad
# step 3 of methods/6_01_*.md reads lung_moscot_clean.h5ad. The script that made it from lung_moscot.h5ad is not in this repository; the reader
# must provide that file (or set DEVO_MOSCOT_H5AD=lung_moscot.h5ad, which can give a pairing that differs from the pairing of the paper).
[ -s "$DS/lung_moscot/${DEVO_MOSCOT_H5AD:-lung_moscot_clean.h5ad}" ] || { echo "missing $DS/lung_moscot/${DEVO_MOSCOT_H5AD:-lung_moscot_clean.h5ad} (see the Notes of methods/6_01_lung_dataset_pairs_training_prediction.md)"; exit 1; }
$PYM $HERE/43_moscot_all_pairs.py             # step 3 of methods/6_01_*.md: optimal-transport pairs for all patients
$PYM $HERE/44_build_moscot_npy.py             # step 4 of methods/6_01_*.md: patient split -> $DS/lung_moscot_npy
DEVO_LU_ROOT=$DS/lung_moscot_npy $PY $HERE/126b_lung_latent_basis.py   # step 4 of methods/6_01_*.md: z-score basis (training patients)
[ -s "$DS/lung_moscot_npy/latent_basis_train.npz" ] || { echo "missing latent basis"; exit 1; }
echo "lung data DONE"
