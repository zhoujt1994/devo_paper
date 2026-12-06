#!/bin/bash
# One-step and rollout inference of one Devo model on the held-out stages (step 1 of methods/2_05_embryo_benchmark_inference.md).
#
#   MODEL=v2u_hoct_symdrop_latae200r5_s42 KIND=mouse bash run_benchmark_inference.sh
#   MODEL=v2u_hoct_symdrop_latae200r5_s42 KIND=zebra bash run_benchmark_inference.sh
#
# MODEL is a name of scoring/manifest.py (family devo). The checkpoint and every DEVO_* variable of the model come from the
# manifest: `env`, replaced by `env_by_kind[KIND]` when the model declares one (the models trained with symmetric dropout of
# the stage text and of the scalar u run with u only on mouse and with the stage text only on zebrafish).
#   KIND=mouse   6 held-out pairs (stages.py), then the rollout E3.5 -> E13.5 (18 steps)
#   KIND=zebra   5 scored pairs (hpf4.8, hpf7, hpf8, hpf11, hpf12), then the rollout hpf3.3 -> hpf24 (14 steps);
#                the prediction tag carries the infix `_zebra`
#
# Inputs:  $DEVO_PAPER_WORK/embryo/checkpoints/<run_name>/model_step<N>.pt, the processed atlases, the conditioning tables.
# Outputs: $DEVO_PAPER_WORK/embryo/predictions/<run_name>/pred_<MODEL>[_zebra][_rollout]_<stage>_unknown.npy
#          (<run_name> = MODEL without the suffix `_both` or `_emean`, which mark a second inference of the same checkpoint).
# An existing one-step prediction is kept; the rollout is always generated again.
# The sampler is not seeded: a second run gives a different draw of the same distribution.
#
# resources used: 1 GPU, 96 GB requested. Measured: mouse (6 pairs and rollout) 15 min 55 s, peak memory 16.9 GB;
# zebrafish (5 pairs and rollout) 11 min 37 s, peak memory 4.7 GB.
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"
: "${MODEL:?set MODEL to a model name of scoring/manifest.py}"
: "${DEVO_PKG:?set DEVO_PKG to the checkout of the Devo package}"
KIND=${KIND:-mouse}
HERE="$DEVO_PAPER_REPO/pipeline/embryo/inference"
export PYTHONPATH="$DEVO_PKG${PYTHONPATH:+:$PYTHONPATH}"

# Clear every per-model variable, then apply only what the manifest declares for this model and kind.
unset DEVO_ZSCORE_STATS DEVO_NO_TEXT_EMBED DEVO_NO_U_EMBED DEVO_NO_DELTA_U DEVO_ZINB_EMIT \
      DEVO_DISEASE_EMBED_PATH DEVO_BATCH_KEY_PRE DEVO_INFER_BATCH_KEY DEVO_STAGE_EMBED_PATH \
      DEVO_GF_EMBED_PATH DEVO_SPECIES_EMBED_PATH DEVO_SCM DEVO_FM DEVO_DELTA_U_COND \
      DEVO_LATENT DEVO_LATENT_K DEVO_LATENT_BASIS DEVO_SRC_POOL_K DEVO_SAMPLE_CLAMP DEVO_FM_STEPS || true
eval "$(python - "$MODEL" "$KIND" <<'PY'
import shlex, sys
from pathlib import Path
import os
sys.path.insert(0, os.path.join(os.environ["DEVO_PAPER_REPO"], "pipeline", "embryo", "scoring"))
import eval_paths as P
import manifest as M
m = M.BY_NAME.get(sys.argv[1])
if m is None or m["family"] != "devo":
    sys.exit(f"echo 'FATAL: {sys.argv[1]} is not a devo model of the manifest'; exit 1")
env = dict((m.get("env_by_kind") or {}).get(sys.argv[2], m.get("env") or {}))
for k, v in sorted(env.items()):
    print(f"export {k}={shlex.quote(str(v))}")
print(f"CKPT={shlex.quote(m['ckpt'])}")
print(f"RUN={shlex.quote(M.run_name(m['name']))}")
print(f"OUT={shlex.quote(str(P.PRED / M.run_name(m['name'])))}")
print(f"EMBED={shlex.quote(str(P.EMBED))}")
PY
)"
[ -s "$CKPT" ] || { echo "FATAL: checkpoint missing: $CKPT"; exit 1; }
mkdir -p "$OUT"
export DEVO_STAGE_U_PATH="$EMBED/stage_U_label_v2_alltime.tsv"
# Default table of the stage text; a model trained with the one-hot stage table declares its own in the manifest.
: "${DEVO_STAGE_EMBED_PATH:=$EMBED/GPT_embeddings_stage_alltime.tsv}"; export DEVO_STAGE_EMBED_PATH
FM=${DEVO_FM:-true}; SCM=${DEVO_SCM:-isolated}; DU=${DEVO_DELTA_U_COND:-true}
echo "=== $MODEL | kind=$KIND | run=$RUN | ckpt=$CKPT ==="
env | grep -E "^DEVO_" | sed 's/^/    /' || true
ARGS=(--model_path "$CKPT" --out_dir "$OUT" --llama false --flow_matching "$FM" --source_cond_mode "$SCM"
      --residual_target false --delta_u_cond "$DU" --cond_mode unknown)
# The Devo package reads its default embedding tables (species, disease, drug) from ../datasets relative to the working
# directory, so the two scripts run in $DEVO_PAPER_WORK/embryo/checkpoints, as the training launcher does.
cd "$DEVO_PAPER_WORK/embryo/checkpoints"
case "$KIND" in
  mouse)
    python "$HERE/run_inference.py" --model_name "$MODEL" "${ARGS[@]}" --stage_set heldout
    python "$HERE/run_inference_rollout.py" --model_name "${MODEL}_rollout" "${ARGS[@]}" --start_stage E3.5 --end_stage E13.5 ;;
  zebra)
    declare -A ZSRC=( [hpf4.8]=hpf4.3 [hpf7]=hpf6 [hpf8]=hpf7 [hpf11]=hpf10 [hpf12]=hpf11 )
    for T in hpf4.8 hpf7 hpf8 hpf11 hpf12; do
      python "$HERE/run_inference.py" --model_name "${MODEL}_zebra" "${ARGS[@]}" --species zebrafish --pair "${T}:${ZSRC[$T]}"
    done
    python "$HERE/run_inference_rollout.py" --model_name "${MODEL}_zebra_rollout" "${ARGS[@]}" --species zebrafish \
      --start_stage hpf3.3 --end_stage hpf24 ;;
  *) echo "FATAL: unknown KIND=$KIND (mouse or zebra)"; exit 1 ;;
esac
echo "INFER_DONE $MODEL $KIND"
