#!/bin/bash
#SBATCH --job-name=zdv
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=4:00:00
#SBATCH --requeue
# Step 2 of methods/4b_02_zebrafish_training_and_predictions.md. One Devo training on one held-out set of the zebrafish knockout benchmark.
# resources used: 1 GPU (H100), 8 CPU, 48 GB; 19 min (random initialization, zebrafish data only) to 39 min (fine-tuning with the
# embryo data) for 30,000 steps at batch 512.
#
# Environment: ARM (gene_ft | gene_sc | lat_ft | lat_sc), H (H1 | H2 | H2strict | H3 | H4), SEED (42, 1, 2; default 42),
#              STEPS (30000), SAVE_INT (3000), NAME (default zs_<ARM>_<H>_s<SEED>).
#              DEVO_PKG = checkout of the Devo package. PY_DEVO = python of the Devo environment (default: python).
#   lat_sc  Devo of the paper for this benchmark: latent model, random initialization, zebrafish knockout data only
#   lat_ft  latent model, initialized from the embryo model (step counter and learning-rate schedule restart, new optimizer),
#           trained on 0.80 zebrafish knockout data + 0.20 embryo data
#   gene_sc / gene_ft  the same two arms for the gene-space model (run for H1, H2, H2strict and H3, seed 42 only)
# The python call is that of the embryo model with: data variant `zscape`, conditioning on the scalar stage u only
# (DEVO_NO_TEXT_EMBED=1; the two stage-drop probabilities of 0.3 then have no effect), and the stage and drug tables of
# step 5 of methods/4b_01_zebrafish_atlas_and_designs.md.
# Inputs:  $DEVO_PAPER_WORK/zebrafish/data/devo_zarr/zscape_<H>_train.zarr (step 1 of methods/4b_02_zebrafish_training_and_predictions.md), data/tables/ (step 5 of methods/4b_01_zebrafish_atlas_and_designs.md);
#          lat_*: the latent basis of the embryo model; *_ft: the checkpoint of the embryo model and its three training zarrs
# Outputs: $DEVO_PAPER_WORK/zebrafish/runs/output_<NAME>/{model_step030000.pt, env.txt, progress.csv, log.txt}
# Usage:   ARM=lat_sc H=H4 SEED=42 bash pipeline/zebrafish/training/run_devo_train.sh        (or sbatch --export=ALL,ARM=...,H=...)
set -eo pipefail
: "${ARM:?set ARM}" "${H:?set H}" "${DEVO_PKG:?set DEVO_PKG to the checkout of the Devo package}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
B=$DEVO_PAPER_WORK/zebrafish
EMB=${ZSCAPE_EMBRYO_WORK:-$DEVO_PAPER_WORK/embryo}          # products of the embryo part of the pipeline
PY=${PY_DEVO:-python}
export PYTHONPATH=$DEVO_PKG:$PYTHONPATH
# clear every inherited model switch of the Devo package, then set the ones of this benchmark
for v in $(env | grep -o '^DEVO_[A-Z_]*' | grep -v -E '^DEVO_(PKG|PAPER_[A-Z]*)$' || true); do unset $v; done
export DEVO_STAGE_U_PATH=$B/data/tables/stage_U_label_v2_alltime_zscape.tsv
export DEVO_STAGE_EMBED_PATH=$B/data/tables/GPT_embeddings_stage_alltime_zscape_UONLY.tsv
export DEVO_DRUG_EMBED_PATH=$B/data/tables/GPT_embeddings_drug_zscape.tsv
export DEVO_NO_TEXT_EMBED=1 DEVO_TRAIN_SPLIT_ONLY=1 DEVO_HELDOUT_CT=1 DEVO_EXCLUDE_STAGES="embryonic day 8.55"
export DEVO_P_STAGE_TEXT_DROP=0.3 DEVO_P_STAGE_U_DROP=0.3
export ZSCAPE_ZARR=$B/data/devo_zarr/zscape_${H}_train.zarr
export ZSCAPE_ANCHOR_DIR=${ZSCAPE_ANCHOR_DIR:-$EMB/zarr}
case "$ARM" in
  gene_ft) FT_BASE=${FT_BASE:-$EMB/checkpoints/v2u_hoct_symdrop_s42/model_step030000.pt}; export ZSCAPE_ANCHOR=1 ;;
  gene_sc) FT_BASE=""; export ZSCAPE_ANCHOR=0 ;;
  lat_ft)  FT_BASE=${FT_BASE:-$EMB/checkpoints/v2u_hoct_symdrop_latae200r5_s42/model_step030000.pt}; export ZSCAPE_ANCHOR=1 ;;
  lat_sc)  FT_BASE=""; export ZSCAPE_ANCHOR=0 ;;
  *) echo "bad ARM $ARM"; exit 2 ;;
esac
if [[ $ARM == lat_* ]]; then
  export DEVO_LATENT=ae DEVO_LATENT_K=200 DEVO_LATENT_REC=5.0 DEVO_LATENT_BASIS=${ZSCAPE_LATENT_BASIS:-$EMB/latent/basis_embryo_train.npz}
fi
SEED=${SEED:-42}; NAME=${NAME:-zs_${ARM}_${H}_s${SEED}}; STEPS=${STEPS:-30000}; SAVE_INT=${SAVE_INT:-3000}
RUNS=$B/runs; OUT=$RUNS/output_$NAME; mkdir -p "$OUT"; cd "$RUNS"
env | grep -E '^(DEVO_|ZSCAPE_)' | sort > "$OUT/env.txt"; echo "ARM=$ARM H=$H STEPS=$STEPS SAVE_INT=$SAVE_INT SEED=$SEED FT_BASE=${FT_BASE:-none}" >> "$OUT/env.txt"
# Checkpoint housekeeping (python, so that every removed file is named explicitly inside the run folder):
#   guard   a save is not atomic; before (re)starting, the newest model_step*.pt is test-loaded and removed if it is truncated
#   prune   delete every EMA copy (inference uses the non-EMA weights); keep the 2 newest model_step/opt pairs and the final step
#   final   keep the final weights only
housekeep() {
  $PY - "$OUT" "$STEPS" "$1" <<'PYEOF'
import sys, os, glob, re
out, steps, mode = sys.argv[1], int(sys.argv[2]), sys.argv[3]
assert os.path.basename(out).startswith('output_'), out
step = lambda f: int(re.search(r'model_step(\d+)\.pt$', f).group(1))
ms = sorted(glob.glob(os.path.join(out, 'model_step*.pt')), key=step)
def drop(s, with_model=True):
    for n in ([f'model_step{s:06d}.pt'] if with_model else []) + [f'opt{s:06d}.pt', f'model_0.9999_step{s:06d}.pt']:
        p = os.path.join(out, n)
        if os.path.isfile(p): os.remove(p)
if mode == 'guard':
    import torch
    while ms:
        try: torch.load(ms[-1], map_location='cpu', weights_only=False); break
        except Exception: print('removing truncated', ms[-1], flush=True); drop(step(ms.pop()))
elif mode == 'prune':
    for p in glob.glob(os.path.join(out, 'model_0.9999_step*.pt')): os.remove(p)
    for f in ms[:-2]:
        if step(f) != steps: drop(step(f))
elif mode == 'final':
    fin = os.path.join(out, f'model_step{steps:06d}.pt')
    assert os.path.getsize(fin) > 0
    import torch; torch.load(fin, map_location='cpu', weights_only=False)
    for f in ms:
        if f != fin: os.remove(f)
    for p in glob.glob(os.path.join(out, 'opt*.pt')) + glob.glob(os.path.join(out, 'model_0.9999*.pt')): os.remove(p)
PYEOF
}
housekeep guard
# fine-tuning: the embryo checkpoint is copied to model.pt, so that the step counter and the learning-rate schedule start at 0
if [ -n "$FT_BASE" ] && ! ls "$OUT"/model_step*.pt >/dev/null 2>&1 && [ ! -f "$OUT/model.pt" ]; then cp "$FT_BASE" "$OUT/model.pt"; echo "[ft] seeded model.pt from the embryo checkpoint (step counter + LR restart)"; fi
( while sleep 60; do housekeep prune; done ) & PRUNE=$!
echo "=== $NAME host=$(hostname) $(date) ==="
$PY "$HERE/train_otv4_ar_zscape.py" --name "$NAME" --data zscape --flow_matching true --source_cond_mode isolated \
  --residual_target false --delta_u_cond true --lr 1e-4 --lambda_contrastive 0.0 --random_frame_pairs true --llama false \
  --lambda_moment 1.0 --steps $STEPS --save_interval $SAVE_INT --seed $SEED
kill $PRUNE 2>/dev/null || true
housekeep final || { echo "FATAL: final checkpoint of $NAME missing or unreadable"; exit 1; }
echo "DEVO_TRAIN_DONE $NAME $(date)"
