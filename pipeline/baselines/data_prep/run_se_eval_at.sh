#!/bin/bash
# Step 4 of methods/2_10_baselines_state.md: SE-600M embeddings of the evaluation source cells (STATE-embed only).
# What it does: writes the frame-0 cells of the 11 test zarrs as h5ads (make_se_eval_h5ads.py), embeds them in ONE
#               `state emb transform` call over the concatenated file, and splits the result back. Row order is kept
#               and checked, so that prediction row i still descends from source row i (Tasks 5 and 6 need this).
# Inputs:  work/embryo/scores/ref/test_zarrs/, work/embryo/datasets/mouse_data/ (gene names), the SE-600M folder
# Outputs: <state_data>/se_eval/<src>_<tgt>.h5ad (6 mouse pairs), zebrafish_<src>_<tgt>.h5ad (5 pairs), each with
#          obsm['X_se'] (2,500 x 2,058) and obsm['X_hvg']; se_eval/_ALL.h5ad is the concatenated working file
# Resources of the original run: 1 GPU, 8 CPUs, 96 GB requested, 2 h limit.
# Run this script BEFORE make_se_t3b_seed.sh: the concatenation expects exactly 11 files besides _ALL.h5ad in se_eval/.
#
# Pinned to the SAME SE_BS as the training embed. The embeddings are batch-size dependent
# (per-cell cosine 0.9975 between batch sizes, fp16 reduction order), so a test set embedded at a
# different batch size than the training set is a silent train/test representation mismatch.
set -e -o pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/state_env.sh"
SE_BS=${SE_BS:-128}
cd "$SD"

echo "=== rebuild eval h5ads from the test zarrs $(date +%T) ==="
$ST_PY "$HERE/make_se_eval_h5ads.py" both

echo "=== concat -> one file $(date +%T) ==="
$ST_PY - <<'PY'
import anndata as ad, glob, os, numpy as np, pandas as pd
fs = sorted(f for f in glob.glob("se_eval/*.h5ad") if not f.endswith("_ALL.h5ad"))
assert len(fs) == 11, f"expected 11 scored pairs, got {len(fs)}: {fs}"
parts = []
for f in fs:
    a = ad.read_h5ad(f)
    a.obs["_src_file"] = os.path.basename(f)
    a.obs["_row"] = np.arange(a.n_obs)          # row order is the contract; carry it explicitly
    parts.append(a)
allx = ad.concat(parts, join="outer", index_unique=None)
allx.obs_names = [str(i) for i in range(allx.n_obs)]
allx.write_h5ad("se_eval/_ALL.h5ad")
print("concat:", allx.shape, "from", len(fs), "files", flush=True)
PY

echo "=== SE transform (ONE call, batch-size $SE_BS) $(date +%T) ==="
T0=$(date +%s)
$ST_CLI emb transform --model-folder $SE --checkpoint $SE/se600m_epoch15.ckpt \
  --input se_eval/_ALL.h5ad --output se_eval/_ALL.h5ad --embed-key X_se \
  --protein-embeddings $SE/protein_embeddings.pt --batch-size $SE_BS 2>&1 | tail -2
echo "eval embed took $(( $(date +%s) - T0 ))s"

echo "=== split back, verifying row alignment $(date +%T) ==="
$ST_PY - <<'PY'
import anndata as ad, numpy as np, os
allx = ad.read_h5ad("se_eval/_ALL.h5ad")
assert "X_se" in allx.obsm, "no X_se after transform"
for f in sorted(set(allx.obs["_src_file"])):
    m = (allx.obs["_src_file"] == f).values
    sub = allx[m]
    order = np.argsort(sub.obs["_row"].values)          # restore the zarr's row order exactly
    sub = sub[order]
    assert np.array_equal(sub.obs["_row"].values, np.arange(sub.n_obs)), f"row gap in {f}"
    out = ad.read_h5ad(f"se_eval/{f}")
    assert out.n_obs == sub.n_obs, f"{f}: {out.n_obs} vs {sub.n_obs}"
    # X_hvg must still match cell-for-cell -- proves the split did not permute anything
    assert np.allclose(out.obsm["X_hvg"], sub.obsm["X_hvg"], atol=1e-5), f"{f}: X_hvg mismatch after split"
    out.obsm["X_se"] = np.asarray(sub.obsm["X_se"], dtype=np.float32)
    out.write_h5ad(f"se_eval/{f}")
    print(f"  {f:30s} X_se {out.obsm['X_se'].shape} written, row order verified", flush=True)
PY
echo "SE_EVAL_AT_DONE $(date +%T)"
