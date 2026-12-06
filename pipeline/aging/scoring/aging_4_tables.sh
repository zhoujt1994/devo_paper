#!/bin/bash
# Every table of Figure 5 and Figures S13 to S15 that is computed from the stores, the rollouts (step 3 of methods/5_02_*.md) and
# the attributions (step 1 of methods/5_04_*.md). CPU only. The script runs, in this order: step 6 of
# methods/5_01_aging_atlas_registration_pairs.md, step 5 of methods/5_02_aging_training_rollout_pairing_rule.md, steps 1 to 4 of
# methods/5_03_aging_change_accuracy_single_genes.md, steps 2 to 4, 6 and 7 of methods/5_04_aging_microenvironment_attribution.md,
# steps 1, 2 and 4 of methods/5_05_aging_regional_rate.md and step 9 of methods/5_04_aging_microenvironment_attribution.md.
# The drawing scripts under code/aging are run as these pages describe.
# Usage : bash aging_4_tables.sh
# Input : $DEVO_PAPER_WORK/aging/{datasets, results/aging_rollout_h5ct, results/niche_ig/aging/{ig.pkl, ig_perm.pkl}}
# Output: $DEVO_PAPER_WORK/aging/tables/{aging, supp_niche, regional}/ and results/niche_ig/aging/
# Resources: 8 CPU threads, 32 GB; about 25 minutes for this script and its lung counterpart together.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); source "$HERE/../../env.sh"
PY=${PY:-python}; W=$DEVO_PAPER_WORK/aging; cd "$W"
export NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
mkdir -p tables/aging tables/supp_niche tables/regional

# step 6 of methods/5_01_*.md and step 5 of methods/5_02_*.md (Figure S13): they read the six-arm aging_gene_groups.csv of step 4 of methods/5_02_*.md; step 1 of methods/5_03_*.md writes that file again for two arms
if [ -f datasets/aging_h5ct_rand/train_pairs.parquet ] && [ -f datasets/aging_h5ct_fwd/train_pairs.parquet ]; then
  $PY "$HERE/prep_aging_supp_alignment.py"; $PY "$HERE/prep_aging_matching.py"
else echo "   step 6 of methods/5_01_*.md and step 5 of methods/5_02_*.md skipped: datasets/aging_h5ct_{fwd,rand}/train_pairs.parquet are missing"; fi

# steps 1 to 4 of methods/5_03_*.md (Figure 5B to G, Figure S14)
DEVO_AG_DATA_ROOT="$W/datasets/aging_h5ct_fwd" DEVO_AG_IN=results/aging_rollout_h5ct \
  DEVO_AG_ARMS=aging_h5ct_latent_sp_ot50,aging_h5ct_latent_nosp_ot50 $PY "$HERE/136_aging_gene_rescore.py"
$PY "$HERE/prep_linsc_aging.py"
$PY "$HERE/prep_aging_figure.py"
$PY "$HERE/prep_aging_maps.py"

# steps 2 to 4, 6 and 7 of methods/5_04_*.md and steps 1 and 2 of methods/5_05_*.md (Figure 5H to J, Figure S15)
$PY "$HERE/151_niche_ig_report.py" aging
$PY "$HERE/154_niche_ig_celltype.py"
$PY "$HERE/prep_niche_aging.py"            # step 4 of methods/5_04_*.md
$PY "$HERE/155_niche_composition_split.py" # step 6 of methods/5_04_*.md: reads d_gene_ig_vs_region.csv of step 4 of methods/5_04_*.md
$PY "$HERE/prep_niche_aging.py"            # step 6 of methods/5_04_*.md: adds ij_composition_split.csv
$PY "$HERE/prep_gain_vs_nospatial.py"
$PY "$HERE/prep_region_aging.py"
$PY "$HERE/prep_region_models.py"

# step 9 of methods/5_04_*.md and step 4 of methods/5_05_*.md (Figure 5K, Figure S15E)
$PY "$HERE/regional_aging_speed.py"
$PY "$HERE/region_decoding.py"
echo "aging tables DONE -> $W/tables"
