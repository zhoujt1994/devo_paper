#!/bin/bash
# Step 1 of methods/5_02_aging_training_rollout_pairing_rule.md: train the aging models (run_aging_ctonly.sh, one process per arm).
# The paper uses sp_ot50 (Devo spatial) and nosp_ot50 (Devo no spatial) in Figure 5 and Figures S14 and S15, and all six arms
# {sp, nosp} x {ot50, fwd, rand} in Figure S13C.
# Usage : bash aging_2_train.sh [ARMS] [GPUS]
#   default ARMS="sp_ot50 nosp_ot50", GPUS="0 1"; all six arms: ARMS="sp_ot50 nosp_ot50 sp_fwd nosp_fwd sp_rand nosp_rand"
# Output: $DEVO_PAPER_WORK/aging/aging_h5ct_latent_<arm>/
set -eu
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); source "$HERE/../../env.sh"
W=$DEVO_PAPER_WORK/aging; mkdir -p "$W/logs"
ARMS=(${1:-sp_ot50 nosp_ot50}); GPUS=(${2:-0 1})
for i in "${!ARMS[@]}"; do a=${ARMS[$i]}; g=${GPUS[$((i % ${#GPUS[@]}))]}
  CT_PREFIX=aging_h5ct bash $HERE/run_aging_ctonly.sh $a $g > "$W/logs/run_aging_h5ct_$a.out" 2>&1 &
done; wait
n=0; for a in "${ARMS[@]}"; do [ -s "$W/aging_h5ct_latent_$a/model_0.9999.pt" ] && n=$((n+1)) || echo "missing EMA weights of $a"; done
[ "$n" = "${#ARMS[@]}" ] || exit 1
echo "aging training DONE ($n arms)"
