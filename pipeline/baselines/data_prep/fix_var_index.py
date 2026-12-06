"""Repair var/_index of an h5ad that `state emb transform` rewrote (data preparation; steps 2 and 4 of methods/2_10_baselines_state.md).

Input and output   the h5ad files given as arguments (glob patterns allowed); they are changed in place.
Called by run_se_rp_reuse.sh and make_se_t3b_seed.sh.

Notes of the original script
----------------------------
Rewrite var/_index from a nullable-string-array GROUP back to a plain string DATASET.

`state emb transform` round-trips the h5ad through a newer anndata, which serialises a string index
as {'mask','values'} under encoding-type 'nullable-string-array'. cell_load's get_gene_names falls
back to `h5_file["var/_index"][:]`, and slicing a Group raises

    TypeError: Accessing a group is done with bytes or str, not <class 'slice'>

after the earlier `var/gene_name` lookups KeyError. Only the SE variant hits it, because
store_raw_expression (embed_key != X_hvg and output_space == gene) is what makes the trainer ask
for gene names at all -- the expr variant never calls it, which is why expr trained fine off the
byte-identical gene build.

The names themselves are fine; this only changes the container. Verifies content is preserved.
"""
import glob
import os
import sys

import h5py
import numpy as np

def fix(path):
    with h5py.File(path, "a") as h:
        v = h["var"]
        if "_index" not in v or not isinstance(v["_index"], h5py.Group):
            return "ok"
        vals = v["_index"]["values"][:]
        mask = v["_index"]["mask"][:] if "mask" in v["_index"] else None
        if mask is not None and mask.any():
            raise ValueError(f"{path}: var/_index has {mask.sum()} NA entries; refusing to guess")
        before = [x.decode() if isinstance(x, bytes) else str(x) for x in vals]
        del v["_index"]
        v.create_dataset("_index", data=np.array(vals, dtype=object),
                         dtype=h5py.special_dtype(vlen=str))
        v.attrs["_index"] = "_index"
        after = [x.decode() if isinstance(x, bytes) else str(x) for x in v["_index"][:]]
        assert before == after, f"{path}: gene names changed during repair"
        return f"fixed ({len(after)} genes, e.g. {after[:3]})"

if __name__ == "__main__":
    targets = []
    for pat in sys.argv[1:]:
        targets += sorted(glob.glob(pat))
    if not targets:
        raise SystemExit("no files matched")
    for t in targets:
        print(f"  {os.path.basename(t):44s} {fix(t)}", flush=True)
