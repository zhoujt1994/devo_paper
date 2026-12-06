#!/bin/bash
# Step 2 of methods/2_10_baselines_state.md: SE-600M embeddings of the adjacent build (the embedding cache).
# What it does: writes the SE input h5ads from <state_data>/state_xsp_at (make_state_se.py), then adds
#               obsm['X_se'] (2,058 dimensions) with `state emb transform`. The encoder is pretrained and frozen.
# Inputs:  <state_data>/state_xsp_at/ (step 1), the SE-600M folder ($STATE_SE600M; se600m_epoch15.ckpt, protein_embeddings.pt)
# Outputs: <state_data>/state_se_at/data/dev.h5ad with obsm['X_se'], <state_data>/state_se_at/infer/*.h5ad
# Resources of the original run: 1 GPU, 8 CPUs, 200 GB requested, 8 h limit.
#
# --batch-size is passed EXPLICITLY. The default is 8, which made an earlier embedding take about 32 min for
# 300k cells (about 156 cells/s).
set -e -o pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/state_env.sh"
XSP=$SD/state_xsp_at; O=$SD/state_se_at
echo "=== build SE inputs $(date +%T) ==="
STATE_XSP=$XSP STATE_SE_OUT=$O $ST_PY "$HERE/make_state_se.py"
# SE_BS is PINNED for every file. Do NOT reintroduce a fallback ladder: the embeddings are
# batch-size dependent -- bs 8 / 32 / 128 differ by mean|diff| 0.00148 (~8% of the 0.0184 mean
# magnitude, per-cell cosine 0.9975), and the max diffs land on exact fp16 steps (0.0546875),
# i.e. mixed-precision reduction order changing with batch shape. A ladder would embed the train
# file at one batch size and an infer file at another, putting them on subtly different
# representations. Pinning costs nothing: 8 -> 128 is only a 5% speedup (355s vs 336s per 20k
# cells) because SE-600M is compute-bound per cell, not batch-bound.
SE_BS=${SE_BS:-128}
xform () {
  $ST_CLI emb transform --model-folder $SE --checkpoint $SE/se600m_epoch15.ckpt \
    --input "$1" --output "$1" --embed-key X_se \
    --protein-embeddings $SE/protein_embeddings.pt --batch-size $SE_BS 2>&1 | tail -1
}
echo "=== SE transform TRAIN $(date +%T) ==="
T0=$(date +%s); xform $O/data/dev.h5ad; echo "train embed took $(( $(date +%s) - T0 ))s"
for T in E5.25 E6.75 E7.75 E8.0 E8.25 E8.5a E13.5; do
  [ -f "$O/infer/$T.h5ad" ] && { echo "--- infer $T"; xform $O/infer/$T.h5ad; }
done
$ST_PY -c "
import anndata as ad
a=ad.read_h5ad('$O/data/dev.h5ad',backed='r')
print('FINAL X_se:', a.obsm['X_se'].shape)"
echo "SE_AT_DONE $(date +%T)"
