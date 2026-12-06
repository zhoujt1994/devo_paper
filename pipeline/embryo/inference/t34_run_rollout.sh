#!/bin/bash
# Step 2 of methods/2_14_celltype_specificity_scores.md (called by t34_infer_model.sh): rollout of one Devo model through one stage window of
# scoring/t34/config.py, starting from real cells of the first stage of the window, balanced over the cell types of the panel.
# With WINDOW=e125 (Tasks 3 and 4) this is one step, E12.5 -> E13.5, from the 12,000 seed cells of step 1 of
# methods/2_14_celltype_specificity_scores.md.
#
#   WINDOW=e125 NAME=<run name> [TAG=<suffix of the prediction tag>] NO_TEXT=0|1 NO_U=0|1 bash t34_run_rollout.sh
#
# Inputs:  $DEVO_PAPER_WORK/embryo/checkpoints/<NAME>/model_step<N>.pt (the highest step in the folder is used);
#          the stage tables in $DEVO_PAPER_WORK/embryo/datasets/; the evaluation zarr of the window (built on the first call
#          by run_inference_rollout.py; for e125 it must be the one written by t34_make_seed.py).
# Outputs: $DEVO_PAPER_WORK/embryo/predictions/<NAME>/t34/pred_<NAME><TAG>_td<WINDOW>_<stage>_unknown.npy (cells x 1925 genes,
#          log-normalised) and seed_<NAME><TAG>_td<WINDOW>_unknown.npz (the real seed cells and their cell types).
# Calls the Devo package through inference/run_inference_rollout.py (PYTHONPATH=$DEVO_PKG).
# resources used: 1 GPU, 3.5 GB of 96 GB requested, 3 to 4 minutes per model (window e125, 12,000 cells)
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"
: "${DEVO_PKG:?set DEVO_PKG to the checkout of the Devo package}"
export PYTHONPATH="$DEVO_PKG:$PYTHONPATH"
EMB=$DEVO_PAPER_WORK/embryo/datasets
export DEVO_STAGE_U_PATH=$EMB/stage_U_label_v2_alltime.tsv
# default, not an override: an arm trained with the one-hot stage table must see the same table (set by t34_infer_model.sh)
: "${DEVO_STAGE_EMBED_PATH:=$EMB/GPT_embeddings_stage_alltime.tsv}"; export DEVO_STAGE_EMBED_PATH
unset DEVO_ZSCORE_STATS          # log-normalised recipe
# Conditioning mode. NO_TEXT=1 removes the stage text (stage scalar u only); NO_U=1 removes the stage scalar u (text only);
# NO_DU=1 removes delta u. The defaults are those of the original launcher (NO_TEXT=1); t34_infer_model.sh always sets
# NO_TEXT and NO_U from the manifest.
[ "${NO_TEXT:-1}" = "1" ] && export DEVO_NO_TEXT_EMBED=1 || unset DEVO_NO_TEXT_EMBED
# ZINB_EMIT=mean: emit the mean of the ZINB head (arms `ZINB emit mean` of Figures S7 and S8)
[ -n "${ZINB_EMIT:-}" ] && export DEVO_ZINB_EMIT="$ZINB_EMIT" || unset DEVO_ZINB_EMIT
[ "${NO_U:-0}" = "1" ]  && export DEVO_NO_U_EMBED=1  || unset DEVO_NO_U_EMBED
[ "${NO_DU:-0}" = "1" ] && export DEVO_NO_DELTA_U=1  || unset DEVO_NO_DELTA_U

WINDOW=${WINDOW:-late}
: "${NAME:?set NAME to a run name under \$DEVO_PAPER_WORK/embryo/checkpoints}"
NCELLS=${NCELLS:-12000}
HERE=$DEVO_PAPER_REPO/pipeline/embryo/inference
TD=$DEVO_PAPER_REPO/pipeline/embryo/scoring/t34
OUT=$DEVO_PAPER_WORK/embryo/predictions/$NAME/t34

# FM (flow matching or diffusion), SCM (source conditioning mode) and delta-u conditioning must match the training of the arm.
FM=${FM:-true}
DU=${DEVO_DELTA_U_COND:-true}; SCM=${SCM:-isolated}
read -r STAGES CTS < <(cd $TD && python -c "
import config as C
w='$WINDOW'
print(','.join(C.WINDOWS[w]), ','.join(C.CELL_TYPES[w]))")
echo "window=$WINDOW  chain=$STAGES"

CKPT=$(ls -1 $DEVO_PAPER_WORK/embryo/checkpoints/${NAME}/model_step*.pt 2>/dev/null | sed -E 's/.*step0*([0-9]+)\.pt/\1 &/' | sort -n | tail -1 | cut -d' ' -f2)
[ -z "$CKPT" ] && { echo "FATAL: no checkpoint in checkpoints/${NAME}"; exit 1; }
mkdir -p "$OUT"
echo "=== temporal-dynamics rollout: $NAME  ckpt=$CKPT ==="

python $HERE/run_inference_rollout.py --model_name "${NAME}${TAG:-}_td${WINDOW}" --model_path "$CKPT" \
    --llama false --flow_matching "$FM" --source_cond_mode "$SCM" \
    --residual_target false --delta_u_cond "$DU" \
    --stages "$STAGES" --cond_mode unknown \
    --n_cells "$NCELLS" --seed_cell_types "$CTS" --seed_tag "_td${WINDOW}" \
    --save_seed_meta true --out_dir "$OUT"
echo "DONE td rollout $WINDOW rc=$?"
