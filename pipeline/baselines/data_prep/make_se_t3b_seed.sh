#!/bin/bash
# Step 4 of methods/2_10_baselines_state.md (second half): SE-600M embeddings of the seed cells of Tasks 3 and 4 (STATE-embed only).
# What it does: writes the 12,000 E12.5 seed cells as an h5ad, adds obsm['X_se'] with `state emb transform`,
#               repairs var/_index and checks that the row order is the order of the seed file.
# Inputs:  work/embryo/scores/t34/seed_t34_e125_exact.npz (keys seed_expr, seed_cell_type), work/embryo/datasets/mouse_data/
#          (gene names), the SE-600M folder
# Output:  <state_data>/se_eval/_t3b_seed.h5ad (12,000 cells; obsm['X_se'] and obsm['X_hvg'])
# Resources of the original run: 1 GPU, 8 CPUs, 96 GB requested, 2 h limit.
#
# SE_BS pinned to the SAME value as the training and eval embeds. Row ORDER is preserved and
# asserted: the scorer pairs prediction row i with seed row i.
set -e -o pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/state_env.sh"
SE_BS=${SE_BS:-128}
SEED_NPZ="$BL_T34_DIR/seed_t34_e125_exact.npz"
mkdir -p "$SD/se_eval"
OUT=$SD/se_eval/_t3b_seed.h5ad

$ST_PY - <<PY
import numpy as np, anndata as ad, pandas as pd, sys
import atlas_io as AC          # lib/ is on PYTHONPATH (lib/paths.sh); load_real is the atlas reader of the scorer
z = np.load("$SEED_NPZ", allow_pickle=True)
X  = np.asarray(z["seed_expr"], dtype=np.float32)          # lognorm genes
ct = np.array([str(c) for c in z["seed_cell_type"]])
vn = np.asarray(AC.load_real("E13.5","mouse")[2], dtype=str)
a = ad.AnnData(X=np.clip(np.expm1(X),0,None).astype(np.float32),   # SE expects pseudo-counts
               obs=pd.DataFrame({"cell_type": ct, "perturbation": ["to_E13.5"]*len(X),
                                 "batch": ["mouse"]*len(X)},
                                index=[str(i) for i in range(len(X))]))
a.obsm["X_hvg"] = X
a.var.index = pd.Index([str(g) for g in vn]).astype(object)
a.var["gene_name"] = [str(g) for g in vn]
a.write_h5ad("$OUT")
print("seed h5ad:", a.shape, flush=True)
PY

$ST_CLI emb transform --model-folder $SE --checkpoint $SE/se600m_epoch15.ckpt \
  --input $OUT --output $OUT --embed-key X_se \
  --protein-embeddings $SE/protein_embeddings.pt --batch-size $SE_BS 2>&1 | tail -1

# the SE round-trip rewrites var/_index as a GROUP; cell_load cannot slice that. Repair before anything reads it.
$ST_PY "$HERE/fix_var_index.py" "$OUT"
$ST_PY - <<PY
import anndata as ad, numpy as np
a = ad.read_h5ad("$OUT")
z = np.load("$SEED_NPZ", allow_pickle=True)
assert np.allclose(a.obsm["X_hvg"], z["seed_expr"], atol=1e-5), "row order changed!"
print("X_se:", a.obsm["X_se"].shape, "| row order verified against the canonical seed")
PY
echo "SE_T3B_DONE"
