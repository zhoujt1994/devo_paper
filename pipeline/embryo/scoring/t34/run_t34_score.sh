#!/bin/bash
# Step 3 of methods/2_14_celltype_specificity_scores.md: pseudobulk of every Tasks 3 and 4 prediction, then the score table.
#
#   bash run_t34_score.sh
#
# The predictions are found by file name, not from a list: every pred_<model>_tde125_E13.5_unknown.npy under
# $DEVO_PAPER_WORK/embryo/predictions/*/t34/ (Devo models, step 2 of methods/2_14_celltype_specificity_scores.md) and $DEVO_PAPER_WORK/baselines/predictions/*/[t34/] (comparison
# methods, pipeline/baselines/). A Devo run has its own seed file next to the prediction; a prediction without one (the
# comparison methods) is grouped with the shared seed file of step 1 of methods/2_14_celltype_specificity_scores.md, from which it was generated.
# Inputs:  the predictions; <T34>/pseudobulk_real_e125.npz and pseudobulk_real_late.npz (step 1 of methods/2_13_temporal_gene_programs.md); <T34>/seed_t34_e125_exact.npz.
# Outputs: <T34>/pseudobulk_gen_e125_<model>_tde125.npz per model; <T34>/laststep_onestep_anova.csv.
# Environment pinned: DEVO_NO_CLIP_GEN=1 (generated values are not floored at 0).
# resources used: 8 CPUs, less than 4 GB; about 4 seconds per pseudobulk and 6 seconds for the score table
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../../../env.sh"
TD=$DEVO_PAPER_REPO/pipeline/embryo/scoring/t34
T34=$DEVO_PAPER_WORK/embryo/scores/t34
cd $TD
export DEVO_NO_CLIP_GEN=1
unset TD_OUTDIR

n=0
for f in $DEVO_PAPER_WORK/embryo/predictions/*/t34/pred_*_tde125_E13.5_unknown.npy \
         $DEVO_PAPER_WORK/baselines/predictions/*/pred_*_tde125_E13.5_unknown.npy \
         $DEVO_PAPER_WORK/baselines/predictions/*/t34/pred_*_tde125_E13.5_unknown.npy; do
  [ -e "$f" ] || continue
  d=$(dirname "$f"); b=$(basename "$f"); m=${b#pred_}; m=${m%_E13.5_unknown.npy}     # -> <model>_tde125
  # The output tag drops `_bal`: laststep_metrics.py names each row by the file name without `pseudobulk_gen_e125_` and
  # `_tde125.npz`, and the cache binds the two linear baselines to the rows `otrajlin` and `lincell`, whose prediction files
  # are named pred_otrajlin_bal_... and pred_lincell_bal_...
  o=${m/_bal_tde125/_tde125}
  SEEDARG=()
  [ -f "$d/seed_${m}_unknown.npz" ] || SEEDARG=(--seed_file "$T34/seed_t34_e125_exact.npz")
  python build_pseudobulk_gen.py --window e125 --model "$m" --per_stage --out_tag "$o" --pred_dir "$d" "${SEEDARG[@]}" \
    || { echo "FAILED pseudobulk for $m (out_tag $o)"; exit 1; }
  n=$((n+1))
done
echo "built $n generated pseudobulks"
[ "$n" -gt 0 ] || { echo "FATAL: no Tasks 3 and 4 prediction found"; exit 1; }
python laststep_metrics.py --panel onestep --deg_test anova
[ -s "$T34/laststep_onestep_anova.csv" ] || { echo "FATAL: score table not written"; exit 1; }
echo T34_SCORE_DONE
