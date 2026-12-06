#!/bin/bash
# Every table of Figure 6 and Figures S16 and S17 that is computed from the store and the prediction dumps of step 6 of
# methods/6_01_*.md. The script runs step 7 of methods/6_01_lung_dataset_pairs_training_prediction.md, steps 1 to 4, 6 and 8 of
# methods/6_02_lung_change_accuracy_composition_states.md and steps 2, 4, 5 and 8 of
# methods/6_03_lung_maps_pairing_weight_niche_embedding.md (the GPU step 7 of that page must have run before). The drawing
# scripts under code/lung are run as these pages describe.
# Usage : bash lung_4_tables.sh      PY = analysis python, PYM = python of the moscot environment (step 4 of methods/6_03_*.md, GPU)
# Input : $DEVO_PAPER_WORK/lung/{datasets/lung_moscot_npy, datasets/lung_moscot, results/lung_visium_s100_dyn10k_*/preds_dump.npz,
#         intermediate/lung_niche_projection_reps.npz (step 7 of methods/6_03_*.md)}
# Output: $DEVO_PAPER_WORK/lung/tables/{lung, supp_general, alpha_sweep}/, results/lung_protocol_benchmark/dyn10k/, results/lung_progression/
# Resources: 8 CPU threads; 1 GPU for step 4 of methods/6_03_*.md; about 25 minutes for this script and its aging counterpart together.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); source "$HERE/../../env.sh"
PY=${PY:-python}; PYM=${PYM:-$PY}; W=$DEVO_PAPER_WORK/lung; cd "$W"
export NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
mkdir -p tables/lung tables/supp_general tables/alpha_sweep
export DEVO_PROT_OUT=results/lung_protocol_benchmark/dyn10k
export DEVO_PROT_MODELS="Dyn 10k spatial=dyn10k_nbrmean:DEVO_lung15_latent_dyn_nbrmean_c10k,Dyn 10k no-spatial=dyn10k_nospat:DEVO_lung15_latent_dyn_nosp_c10k"
$PY "$HERE/130_protocol_benchmark.py"          # step 1 of methods/6_02_*.md
$PY "$HERE/131_celltype_f1_and_comp.py"        # step 2 of methods/6_02_*.md
$PY "$HERE/prep_lung_figure.py"                # step 3 of methods/6_02_*.md: Figure 6B, C, E (fits Linear sc: linsc_lung.py)
$PY "$HERE/prep_patient_composition.py"        # step 4 of methods/6_02_*.md: Figure 6D
$PY "$HERE/score_niche_projection.py" intermediate/lung_niche_projection_reps.npz tables/lung   # step 8 of methods/6_03_*.md: Figure 6F, S17E
$PY "$HERE/prep_lung_supp.py"                  # step 7 of methods/6_01_*.md: Figure S16
$PY "$HERE/prep_state_transition.py"           # step 6 of methods/6_02_*.md: Figure S17A
$PY "$HERE/prep_lung_maps_transitions.py"      # step 2 of methods/6_03_*.md: Figure S17B, C
$PY "$HERE/149_lung_progression_programmes.py" # step 8 of methods/6_02_*.md (needs the full dump of step 6 of methods/6_01_*.md, key Mean_per-transition_x_ct0)
$PY "$HERE/prep_progression.py"                # step 8 of methods/6_02_*.md
$PYM "$HERE/../data_prep/repair_p3.py" 0.5 0.0 0.25 0.9   # step 4 of methods/6_03_*.md: P3 paired again for four values of alpha
$PY "$HERE/score5l.py"                         # step 5 of methods/6_03_*.md: Figure S17D
$PY "$HERE/score5l_linsc.py"                   # step 5 of methods/6_03_*.md
echo "lung tables DONE -> $W/tables"
