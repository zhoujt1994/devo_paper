#!/bin/bash
# Launcher of inference/gen_schwarz2.py for one trained run (step 4 of methods/3_08_asd_token_effect.md).
#   NAME=v2u_schw2_xsp_s42 bash inference/run_schwarz2_gen.sh          (seeds 42, 1, 2; checkpoint at step 50,000)
# Input   $DEVO_PAPER_WORK/organoid_disease/checkpoints/<NAME>/model_step050000.pt
# Output  $DEVO_PAPER_WORK/organoid_disease/schwarz2026/preds2/<NAME>_step050000.npz (must be newer than the job start)
# Resources used: 1 GPU, 8 CPUs, 2 GB (32 GB requested), about 8 minutes per checkpoint.
#SBATCH --job-name=schw2_gen
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --requeue
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"
NAME=${NAME:?set NAME}; STEPS_LIST=${STEPS_LIST:-"050000"}
G="$DEVO_PAPER_REPO/pipeline/organoid_disease"; H="$DEVO_PAPER_WORK/organoid_disease/schwarz2026"; PY=${DEVO_PY:-python}
export PYTHONPATH="${DEVO_PKG:?set DEVO_PKG to the checkout of the Devo package}:$PYTHONPATH"
mkdir -p "$H/logs" "$H/preds2"; MARK=$(mktemp -p "$H/logs" .mark_gen.XXXX); n=0
for S in $STEPS_LIST; do
  CK=$DEVO_PAPER_WORK/organoid_disease/checkpoints/$NAME/model_step$S.pt; [ -f "$CK" ] || { echo "NO_CKPT $CK"; exit 1; }
  $PY -u "$G/inference/gen_schwarz2.py" --ckpt "$CK" --tag "${NAME}_step$S"; n=$((n+1))
done
got=$(find "$H/preds2" -name "${NAME}_step*.npz" -newer "$MARK" | wc -l)
[ "$got" -eq "$n" ] || { echo "EXPECTED $n fresh npz, got $got"; exit 1; }
rm -f "$MARK"; echo "SCHW2_GEN_ALL_DONE $NAME"
