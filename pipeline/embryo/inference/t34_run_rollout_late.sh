#!/bin/bash
# Step 4 of methods/2_13_temporal_gene_programs.md: rollout for Figure 2D and 2E. Real E9.5 seed cells (12,000 cells drawn over the 12 cell
# types of the panel) -> E10.5, E11.5, E12.5 and E13.5 are generated one after the other; the output of each step is the source
# of the next step.
#
#   NAME=v2u_hoct_symdrop_latae200r5_s42 bash t34_run_rollout_late.sh        (also s1 and s2)
#
# Pinned settings of the deployed model: TAG=_uonly, DEVO_LATENT=ae,
# DEVO_LATENT_K=200, DEVO_LATENT_BASIS=<basis of the latent space>, stage text off (NO_TEXT=1), stage scalar u and delta u on.
# Inputs:  $DEVO_PAPER_WORK/embryo/checkpoints/<NAME>/model_step<N>.pt (highest step); stage tables; basis of the latent space;
#          evaluation zarr rollout_E9.5_to_E13.5_unknown_td95 (built on the first call by run_inference_rollout.py and reused
#          by the three seeds, so that the three runs start from the same cells).
# Outputs: $DEVO_PAPER_WORK/embryo/predictions/<NAME>/t34/pred_<NAME>_uonly_td95_<stage>_unknown.npy for the 4 generated stages
#          and seed_<NAME>_uonly_td95_unknown.npz.
# resources used: 1 GPU, 16 CPUs, 6.3 GB of 64 GB requested, 3 to 4 minutes per seed
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"
: "${DEVO_PKG:?set DEVO_PKG to the checkout of the Devo package}"
export PYTHONPATH="$DEVO_PKG:$PYTHONPATH"
EMB=$DEVO_PAPER_WORK/embryo/datasets
export DEVO_STAGE_U_PATH=$EMB/stage_U_label_v2_alltime.tsv
export DEVO_STAGE_EMBED_PATH=$EMB/GPT_embeddings_stage_alltime.tsv
unset DEVO_ZSCORE_STATS          # log-normalised recipe
export DEVO_LATENT=${DEVO_LATENT:-ae} DEVO_LATENT_K=${DEVO_LATENT_K:-200}
export DEVO_LATENT_BASIS=${DEVO_LATENT_BASIS:-$DEVO_PAPER_WORK/embryo/latent/basis_embryo_train.npz}
[ "${NO_TEXT:-1}" = "1" ] && export DEVO_NO_TEXT_EMBED=1 || unset DEVO_NO_TEXT_EMBED
[ "${NO_U:-0}" = "1" ]  && export DEVO_NO_U_EMBED=1  || unset DEVO_NO_U_EMBED
[ "${NO_DU:-0}" = "1" ] && export DEVO_NO_DELTA_U=1  || unset DEVO_NO_DELTA_U

: "${NAME:?set NAME to a run name under \$DEVO_PAPER_WORK/embryo/checkpoints}"
TAG=${TAG-_uonly}
HERE=$DEVO_PAPER_REPO/pipeline/embryo/inference
OUT=$DEVO_PAPER_WORK/embryo/predictions/$NAME/t34
CTS="Di/telencephalon,Hindbrain,Spinal cord (dorsal),Neural crest (PNS glia),Neural crest (PNS neurons),Pre-epidermal keratinocytes,Branchial arch epithelium,Limb mesenchyme progenitors,Osteoblast progenitors B,Splanchnic mesoderm,Endothelium,Amniochorionic mesoderm A"

CKPT=$(ls -1 $DEVO_PAPER_WORK/embryo/checkpoints/${NAME}/model_step*.pt 2>/dev/null | sed -E 's/.*step0*([0-9]+)\.pt/\1 &/' | sort -n | tail -1 | cut -d' ' -f2)
[ -z "$CKPT" ] && { echo "FATAL: no checkpoint in checkpoints/${NAME}"; exit 1; }
mkdir -p "$OUT"
echo "=== temporal-dynamics rollout: $NAME  ckpt=$CKPT ==="

python $HERE/run_inference_rollout.py --model_name "${NAME}${TAG}_td95" --model_path "$CKPT" \
    --llama false --flow_matching true --source_cond_mode isolated \
    --residual_target false --delta_u_cond true \
    --start_stage E9.5 --end_stage E13.5 --cond_mode unknown \
    --n_cells 12000 --seed_cell_types "$CTS" --seed_tag "_td95" \
    --save_seed_meta true --out_dir "$OUT"
echo "DONE td rollout rc=$?"
