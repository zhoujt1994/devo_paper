#!/bin/bash
# Step 2 of methods/2_10_baselines_state.md (second half): the random-pair data set in SE space, without a second embedding.
# What it does: the random-pair build holds the same 249,215 unique cells as the adjacent build, in more pairs.
#               The cached X_se of run_se_at.sh is attached by matching rows on the bytes of X_hvg
#               (make_state_se_reuse.py; it stops if one row has no match), then var/_index is repaired.
# Inputs:  <state_data>/state_xsp_rp/ (step 1), <state_data>/state_se_at/ (run_se_at.sh)
# Outputs: <state_data>/state_se_rp/data/dev.h5ad with obsm['X_se'] and obsm['X_hvg'], infer/*.h5ad, config.toml
# Resources of the original run: CPU only, 8 CPUs, 400 GB requested, 3 h 59 min limit.
# In the original tree the adjacent SE build had been moved to another folder name before this step; here it
# is read where run_se_at.sh writes it.
set -e -o pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/state_env.sh"
echo "=== 1. structure (config, pert_features, infer h5ads) $(date +%T) ==="
STATE_XSP=$SD/state_xsp_rp STATE_SE_OUT=$SD/state_se_rp $ST_PY "$HERE/make_state_se.py"
echo "=== 2. attach cached X_se to the TRAIN file $(date +%T) ==="
$ST_PY "$HERE/make_state_se_reuse.py" \
  $SD/state_se_at/data/dev.h5ad \
  $SD/state_se_rp/data/dev.h5ad \
  $SD/state_se_rp/data/dev.h5ad
echo "=== 3. infer h5ads: same cells as the adjacent build, reuse too $(date +%T) ==="
for f in $SD/state_se_rp/infer/*.h5ad; do
  b=$(basename "$f"); src=$SD/state_se_at/infer/$b
  [ -f "$src" ] || { echo "  no cached source for $b -- leaving as-is"; continue; }
  $ST_PY "$HERE/make_state_se_reuse.py" "$src" "$f" "$f" 2>&1 | tail -1
done
$ST_PY "$HERE/fix_var_index.py" "$SD/state_se_rp/data/dev.h5ad" "$SD/state_se_rp/infer/*.h5ad"
echo "SE_RP_DONE $(date +%T)"
