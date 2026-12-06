"""Write the source cells of the test zarrs as h5ads for the SE-600M encoder (data preparation; step 4 of methods/2_10_baselines_state.md).

Inputs   work/embryo/scores/ref/test_zarrs/<src>_<tgt>_unknown.zarr (mouse, 6 pairs), zebrafish_<src>_<tgt>_unknown.zarr (5 pairs),
         work/embryo/datasets/mouse_data/seurat_object_E13.5_processed.h5ad (gene names)
Outputs  <state_data>/se_eval/<src>_<tgt>.h5ad and zebrafish_<src>_<tgt>.h5ad, 2,500 cells each, in the row order of the zarr
Called by run_se_eval_at.sh, which then adds obsm['X_se'].

Notes of the original script
----------------------------
Write the EVAL test-zarr source cells as h5ads so SE-600M can embed them.

Why this exists. STATE-se consumes 2058-dim SE embeddings, not the 1925-dim expression the eval test
zarrs hold, so `state_aligned_infer.py` (written for the expression variant, which reads genes
straight off the zarr) dies with
    RuntimeError: shape '[1, -1, 2058]' is invalid for input of size 492800   # 492800 = 256 x 1925
The fix is to embed the SAME source cells the other models are scored on, rather than fall back to
`state_se_bal/infer/*.h5ad` -- those are built from the full stage h5ad and are neither the same
cells nor row-aligned to the zarr, which would put STATE-se on a different source from every other
model in the table.

The SE encoder and decoder are PRETRAINED and FIXED (SE-600M); nothing here is trained. This is a
representation change of the eval inputs only.

Output: se_eval/{pair}.h5ad with .X = expm1(lognorm) pseudo-counts (what SE expects as input) and
obsm['X_hvg'] = the lognorm genes, matching make_state_se.py's convention. Row order is the zarr's,
so prediction row i still descends from source row i and T5/T6 stay valid.

Usage: python make_se_eval_h5ads.py [mouse|zebrafish|both]
"""
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import bpaths

import anndata as ad
import numpy as np
import pandas as pd
import zarr

# Folder of the STATE data builds (work/baselines/state_data/; override with STATE_DATA_ROOT).
SD = os.environ.get("STATE_DATA_ROOT", str(bpaths.BL / "state_data"))
TZD = str(bpaths.TEST_ZARR)
OUT = f"{SD}/se_eval"
MOUSE = [("E5.25", "E4.5"), ("E6.75", "E6.5"), ("E7.75", "E7.5"),
         ("E8.25", "E8.0"), ("E8.5a", "E8.25"), ("E13.5", "E12.5")]
ZEBRA = [("hpf4.8", "hpf4.3"), ("hpf7", "hpf6"), ("hpf8", "hpf7"),
         ("hpf11", "hpf10"), ("hpf12", "hpf11")]


def dec(a):
    return np.array([x.decode() if isinstance(x, (bytes, np.bytes_)) else str(x) for x in a])


import atlas_io as _AC          # load_real is the atlas reader of the Tasks 1 and 2 scorer
VAR_NAMES = np.asarray(_AC.load_real("E13.5", "mouse")[2], dtype=str)


def build(sp):
    os.makedirs(OUT, exist_ok=True)
    pairs = MOUSE if sp == "mouse" else ZEBRA
    pfx = "" if sp == "mouse" else f"{sp}_"
    n = 0
    for tgt, src in pairs:
        zp = f"{TZD}/{pfx}{src}_{tgt}_unknown.zarr"
        if not os.path.isdir(zp):
            print(f"  skip {src}->{tgt}: no zarr", flush=True)
            continue
        z = zarr.open(zp, mode="r")
        X = np.asarray(z["video"][:, 0, :], dtype=np.float32)          # frame 0 = SOURCE cells
        ct = np.char.lower(dec(np.asarray(z["real_cell_type"][:, 0])))
        a = ad.AnnData(
            X=np.clip(np.expm1(X), 0, None).astype(np.float32),        # SE expects pseudo-counts
            obs=pd.DataFrame({"cell_type": ct,
                              "perturbation": [f"to_{tgt}"] * len(X),
                              "batch": [sp] * len(X)},
                             index=[str(i) for i in range(len(X))]))
        a.obsm["X_hvg"] = X                                            # lognorm, decoder target
        # REAL gene symbols, not integers: SE-600M maps var names to its protein embeddings and
        # fails with `AssertionError: Column 'None' not found in adata.var` on a bare integer index.
        # Same 1925-symbol order the eval reference and every other h5ad use.
        a.var.index = pd.Index([str(g) for g in VAR_NAMES]).astype(object)
        a.var["gene_name"] = [str(g) for g in VAR_NAMES]
        f = f"{OUT}/{pfx}{src}_{tgt}.h5ad"
        a.write_h5ad(f)
        print(f"  wrote {f}  {a.shape}", flush=True)
        n += 1
    return n


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    total = 0
    for sp in (["mouse", "zebrafish"] if which == "both" else [which]):
        total += build(sp)
    print(f"\nwrote {total} h5ads -> {OUT}\nnext: SE-600M transform to add obsm['X_se']")
