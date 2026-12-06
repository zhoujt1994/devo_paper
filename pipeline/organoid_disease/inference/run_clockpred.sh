#!/bin/bash
# Launcher of inference/gen_clockpred.py for the wild-type model, one seed per job (step 3 of methods/3_07_asd_developmental_delay.md). Two calls per seed:
#   SEED=42 bash inference/run_clockpred.sh                                     moves E14.5 -> P4 and P4 -> P14
#   SEED=42 MOVES=cx_e14:cx_p14 SUF=_e14p14 bash inference/run_clockpred.sh     move E14.5 -> P14
# Input   $DEVO_PAPER_WORK/organoid_disease/checkpoints/v2u_schw2_wt_s<SEED>/model_step050000.pt
# Output  $DEVO_PAPER_WORK/organoid_disease/schwarz2026/preds_cp/v2u_schw2_wt_s<SEED>_step050000<SUF>.npz (must be newer than the job start)
# Resources used: 1 GPU, 8 CPUs, 2 to 5 GB (32 GB requested), 12 minutes (two moves), 6 minutes (one move).
#SBATCH --job-name=cpgen
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --requeue
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"
ARM=wt; SEED=${SEED:?set SEED}
G="$DEVO_PAPER_REPO/pipeline/organoid_disease"; H="$DEVO_PAPER_WORK/organoid_disease/schwarz2026"; PY=${DEVO_PY:-python}
export PYTHONPATH="${DEVO_PKG:?set DEVO_PKG to the checkout of the Devo package}:$PYTHONPATH"
CK=$DEVO_PAPER_WORK/organoid_disease/checkpoints/v2u_schw2_${ARM}_s$SEED/model_step050000.pt; [ -f "$CK" ] || { echo "NO_CKPT $CK"; exit 1; }
TOK=0      # the wild-type-only model never saw the disease tokens
TAG=v2u_schw2_${ARM}_s${SEED}_step050000${SUF:-}; mkdir -p "$H/logs" "$H/preds_cp"; MARK=$(mktemp -p "$H/logs" .mark_cp.XXXX)
$PY -u "$G/inference/gen_clockpred.py" --ckpt "$CK" --tag "$TAG" --tok $TOK ${MOVES:+--moves ${MOVES//+/,}}
[ -n "$(find "$H/preds_cp" -name "$TAG.npz" -newer "$MARK")" ] || { echo "NO FRESH OUTPUT"; exit 1; }
rm -f "$MARK"; echo "CPGEN_DONE $TAG"
