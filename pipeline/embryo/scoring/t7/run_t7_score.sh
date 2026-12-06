#!/bin/bash
# Task 7 scoring: fidelity table, pairwise table and the split table of the latent model (steps 5 and 6 of methods/2_17_steering.md).
#
#   bash run_t7_score.sh                                   every model of ladder_config.MODELS that has predictions
#   T7_SCORE_MODELS=hoct_ctrl_s42,1nn bash run_t7_score.sh only these models; their rows replace the rows of the same models
#                                                          in the existing tables, the other rows are kept
#
# Environment pinned here: DEVO_NO_CLIP_GEN=1 (generated expression is scored without a floor at 0; the tables carry the
# suffix `_noclip`), DEVO_ZSCORE_STATS and DEVO_LEGACY_FC_RATIO unset. DEVO_HELDOUT_CT=1 is exported as in the original
# run; the three scorers do not read it.
#
# Inputs:  $DEVO_PAPER_WORK/embryo/predictions/<run_name>/steer/   (step 3 of methods/2_17_steering.md)
#          $DEVO_PAPER_WORK/baselines/predictions/                 (comparison rows, pipeline/baselines/)
#          $DEVO_PAPER_WORK/embryo/datasets/mouse_data/seurat_object_E8.5a_processed.h5ad
# Outputs: $DEVO_PAPER_WORK/embryo/scores/t7/fidelity_metrics_noclip.csv
#          $DEVO_PAPER_WORK/embryo/scores/t7/pairwise_metrics_noclip.csv
#          $DEVO_PAPER_WORK/embryo/scores/t7/steer_split_hoct_symdrop_latae200r5_3seed.csv
#          $DEVO_PAPER_WORK/embryo/scores/t7/t7_{fidelity,ladder}_noclip.txt   text summaries
#
# resources used: CPU only, 8 CPUs, 96 GB requested for the job that also scored Tasks 3 to 6 (peak memory 10.3 GB for the
# whole job); the three Task 7 scorers together take less than 2 minutes for three models.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../../env.sh"
HERE="$DEVO_PAPER_REPO/pipeline/embryo/scoring/t7"
OUT="$DEVO_PAPER_WORK/embryo/scores/t7"
mkdir -p "$OUT"
export DEVO_NO_CLIP_GEN=1 DEVO_HELDOUT_CT=1
unset DEVO_ZSCORE_STATS DEVO_LEGACY_FC_RATIO || true

_FE=(); _LE=()
if [ -n "${T7_SCORE_MODELS:-}" ]; then
  _FE=("FIDELITY_MODELS=$T7_SCORE_MODELS" "FIDELITY_MERGE=1")
  _LE=("LADDER_MODELS=$T7_SCORE_MODELS" "LADDER_MERGE=1")
fi
cd "$HERE"
env FIDELITY_OUT="$OUT/fidelity_metrics_noclip.csv" "${_FE[@]}" python score_fidelity.py > "$OUT/t7_fidelity_noclip.txt"
env LADDER_OUT="$OUT/pairwise_metrics_noclip.csv" "${_LE[@]}" python score_ladder.py > "$OUT/t7_ladder_noclip.txt"
tail -1 "$OUT/t7_fidelity_noclip.txt"; tail -1 "$OUT/t7_ladder_noclip.txt"

# Split table of the latent model (Figure 2H): the three seeds are averaged inside the scorer.
python score_steer_split.py --model 'hoct_symdrop_latae200r5_s*' --out "$OUT/steer_split_hoct_symdrop_latae200r5_3seed.csv"

for f in fidelity_metrics_noclip.csv pairwise_metrics_noclip.csv steer_split_hoct_symdrop_latae200r5_3seed.csv; do
  [ -s "$OUT/$f" ] || { echo "FATAL: $OUT/$f was not written"; exit 1; }
  echo "$f: $(($(wc -l < "$OUT/$f") - 1)) rows"
done
echo T7_SCORE_DONE
